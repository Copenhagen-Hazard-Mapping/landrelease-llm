# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The check command's work (P5b, owner, 2026-10-13): read-only, for one ontology directory, run by the owner.

1. The tree, through the existing reader: skipped rows and issues by workbook and kind. The reader's issues are plain
   strings, so the kind is the fixed start of each message (`ontology/parse.py`); an unknown start is `other`.
2. The owner's concepts file against the tree: the ID column, every named node, the concept lists and their sizes.
3. The gazetteer, when both boundary files are set: the province aliases; the owner's district table
   (`GAZETTEER_DISTRICTS_FILE`) beside the spatial assignment, with every disagreement listed, never refused.
4. CHM's crosswalk and the owner's file: entries per field and origin, the fallbacks that applied.
5. The corpus, when set: AOAV values neither file covers, the compound values against CHM's marked rows, the mine
   stratum's size; with the gazetteer, the record points against the boundaries (counts only): the crosswalked
   `admin1` province against the province holding the point, and the points in no district.
6. With a second directory: the two trees compared by stable ID.

Everything that would stop a run is listed at the end, and the exit code is 1 then. It logs node IDs, labels, AOAV
values, boundary names and counts; never a description. It writes nothing and connects to nothing.
"""

import json
import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from landrelease_llm.extraction import crosswalk as xw
from landrelease_llm.extraction.concepts import (
    ConceptList,
    Node,
    concept_lists,
    load_concepts_file,
    named_node_problems,
    nodes_of,
    read_stable_ids,
    tree_diff,
)
from landrelease_llm.extraction.corpus import Record, mine_stratum, read_corpus
from landrelease_llm.extraction.gazetteer import (
    ADM1,
    ADM2,
    Unit,
    alias_problems,
    district_provinces,
    district_table_problems,
    read_units,
)
from landrelease_llm.extraction.geometry import contains
from landrelease_llm.extraction.names import NameRules
from landrelease_llm.extraction.problems import Problem, RunRefused
from landrelease_llm.ontology.importer import Ontology, load_ontology
from landrelease_llm.ontology.workbook import read_workbook

logger = logging.getLogger("landrelease_llm.extraction.check")

# The fixed starts of the reader's issue messages (ontology/parse.py), their kind and the workbook they come from.
ISSUE_KINDS = (
    ("exception applied", "exception applied", "landmine"),
    ("exception matched no row", "exception matched no row", "landmine"),
    ("synonym row of", "synonym disagrees with the tree", "synonyms"),
    ("canonical name", "canonical name ambiguous", "synonyms"),
    ("label ", "label repeated", "synonyms"),
)


@dataclass(frozen=True)
class CheckInputs:
    ontology_dir: Path
    concepts_file: Path
    crosswalk_file: Path
    corpus_file: Path | None = None
    adm1_file: Path | None = None
    adm2_file: Path | None = None
    districts_file: Path | None = None
    compare_dir: Path | None = None


@dataclass
class CheckState:
    problems: list[Problem] = field(default_factory=list)
    nodes: dict[str, Node] = field(default_factory=dict)
    lists: dict[str, ConceptList] = field(default_factory=dict)
    provinces: list[Unit] = field(default_factory=list)
    districts: list[Unit] = field(default_factory=list)
    district_province: dict[str, str | None] = field(default_factory=dict)  # the owner's table; empty without it
    records: list[Record] = field(default_factory=list)


def issue_breakdown(ontology: Ontology, ontology_rules: Mapping[str, Any]) -> Counter:
    """(workbook file, kind) -> number of issues."""
    files, ikmaa = ontology_rules["workbooks"], len(ontology_rules["ikmaa_trees"])
    counts: Counter = Counter()
    for position, part in enumerate(ontology.parts):
        for issue in part.issues:
            match = next(((kind, book) for start, kind, book in ISSUE_KINDS if issue.startswith(start)), None)
            kind, book = match or ("other", "ikmaa" if position < ikmaa else "landmine")
            counts[(files[book], kind)] += 1
    return counts


def skipped_breakdown(ontology: Ontology, ontology_rules: Mapping[str, Any]) -> Counter:
    """Workbook file -> rows without any level; the LandMine part carries the synonym workbook's count too."""
    files, ikmaa = ontology_rules["workbooks"], len(ontology_rules["ikmaa_trees"])
    counts: Counter = Counter()
    for position, part in enumerate(ontology.parts):
        counts[files["ikmaa" if position < ikmaa else "landmine"]] += part.skipped
    return counts


def read_nodes(
    directory: Path, ontology_rules: Mapping[str, Any], exceptions: Sequence[Mapping[str, Any]], id_column: str
) -> tuple[Ontology, dict[str, Node], list[Problem]]:
    ontology = load_ontology(directory, ontology_rules, exceptions)
    book = read_workbook(directory / ontology_rules["workbooks"]["ikmaa"])
    stable_ids, problems = read_stable_ids(book, ontology_rules, id_column)
    return ontology, nodes_of(ontology, stable_ids), problems


def check_tree(
    state: CheckState, inputs: CheckInputs, concepts: Mapping[str, Any], ontology_rules: Mapping, exceptions: Sequence
) -> None:
    ontology, state.nodes, problems = read_nodes(inputs.ontology_dir, ontology_rules, exceptions, concepts["id_column"])
    state.problems += problems
    logger.info("== tree %s: %d concepts", inputs.ontology_dir, len(state.nodes))
    for book, count in sorted(skipped_breakdown(ontology, ontology_rules).items()):
        logger.info("  skipped rows, %s: %d", book, count)
    for (book, kind), count in sorted(issue_breakdown(ontology, ontology_rules).items()):
        logger.info("  issues, %s, %s: %d", book, kind, count)
    with_id = sum(1 for node in state.nodes.values() if node.stable_id)
    logger.info("  nodes with a stable ID (column %r): %d", concepts["id_column"], with_id)


def check_lists(state: CheckState, concepts: Mapping[str, Any]) -> None:
    named = named_node_problems(concepts, state.nodes)
    state.problems += named
    logger.info("== concepts file: %d named node(s) not as expected", len(named))
    if named:
        return
    try:
        state.lists = concept_lists(concepts, state.nodes)
    except RunRefused as refused:
        state.problems += refused.problems
        return
    for name, spec in concepts["lists"].items():
        members = next(c for c in state.lists.values() if c.name == name).nodes
        expected = spec.get("expected_count")
        note = "" if expected in (None, len(members)) else f" (expected {expected}; reported, not refused)"
        logger.info("  list %s: %d entries%s; for %s", name, len(members), note, ", ".join(spec.get("used_by", [name])))


def check_gazetteer(state: CheckState, inputs: CheckInputs, rules: Mapping[str, Any]) -> None:
    if not (inputs.adm1_file and inputs.adm2_file):
        logger.info("== gazetteer: not checked (GAZETTEER_ADM1_FILE and GAZETTEER_ADM2_FILE not both set)")
        return
    state.provinces = read_units(inputs.adm1_file, ADM1, rules)
    state.districts = districts = read_units(inputs.adm2_file, ADM2, rules)
    names = NameRules.from_rules(rules)
    state.problems += alias_problems(state.provinces, rules["province_aliases"][rules["country"]], names)
    spatial = district_provinces(districts, state.provinces, rules["gazetteer"]["interior_fractions"])
    logger.info("== gazetteer: %d provinces, %d districts", len(state.provinces), len(districts))
    if inputs.districts_file is None:
        state.problems.append(Problem("districts_file_unset", "GAZETTEER_DISTRICTS_FILE", "the run needs the table"))
        owner: dict[str, Any] = {}
    else:
        table = json.loads(inputs.districts_file.read_text(encoding="utf-8"))
        state.problems += district_table_problems(table, districts, state.provinces, names)
        owner = {key: entry.get("province") for key, entry in table["districts"].items()}
        state.district_province = owner
    log_district_table(districts, owner, spatial)


def _district_line(unit: Unit, owner: Mapping[str, Any], spatial: Mapping[str, str | None]) -> tuple[str, ...]:
    return unit.area_id, unit.name, owner.get(unit.area_id) or "-", spatial[unit.area_id] or "none"


def log_district_table(districts: Sequence[Unit], owner: Mapping[str, Any], spatial: Mapping[str, str | None]) -> None:
    """Each district with the owner's province and the spatial one, then the disagreements and the counts."""
    logger.info("  district -> province (owner's table; spatial):")
    ordered = sorted(districts, key=lambda unit: unit.area_id)
    for unit in ordered:
        logger.info("  %s %s -> %s; spatial %s", *_district_line(unit, owner, spatial))
    differ = [u for u in ordered if owner and owner.get(u.area_id) != spatial[u.area_id]]
    logger.info(
        "  owner's table and spatial assignment disagree on %d district(s) (reported, not refused):", len(differ)
    )
    for unit in differ:
        logger.info("    %s %s: owner %s, spatial %s", *_district_line(unit, owner, spatial))
    counts = Counter((owner.get(unit.area_id) if owner else spatial[unit.area_id]) or "none" for unit in districts)
    for province, count in sorted(counts.items()):
        logger.info("  districts in %s (%s): %d", province, "owner's table" if owner else "spatial", count)


def check_crosswalk(state: CheckState, inputs: CheckInputs, concepts: Mapping, rules: Mapping) -> xw.Crosswalk | None:
    layout = concepts["chm_crosswalk"]
    sheet = xw.read_chm_sheet(inputs.ontology_dir / layout["file"], layout)
    owner = json.loads(inputs.crosswalk_file.read_text(encoding="utf-8"))
    scopes = {aoav: state.lists[name].nodes for name, aoav in rules["reference"].items() if name in state.lists}
    chm, applied, problems = xw.chm_entries(sheet, layout, state.nodes, scopes, owner)
    provinces = (rules["reference"]["province"], {u.area_id for u in state.provinces}) if state.provinces else None
    mine, owner_problems = xw.owner_entries(owner, state.nodes, provinces)
    merged, merge_problems = xw.merge(chm, mine)
    merged.fallbacks_applied = applied
    state.problems += problems + owner_problems + merge_problems
    logger.info("== crosswalk: %s sha256 %s, %d rows with a value", sheet.file_name, sheet.sha256, len(sheet.rows))
    for (name, origin), count in sorted(Counter((e.field, e.origin) for e in merged.entries.values()).items()):
        logger.info("  %s, %s: %d entries", name, origin, count)
    for line in applied:
        logger.info("  fallback applied: %s", line)
    log_fallbacks(xw.fallback_uses(sheet, layout, scopes, owner))
    return merged if not (problems or owner_problems or merge_problems) else None


def log_fallbacks(uses: Sequence[xw.FallbackUse]) -> None:
    """Every fallback of the owner's file, applied or not, so that none applying is stated too."""
    logger.info("  fallbacks in the owner's file: %d; applied: %d", len(uses), sum(1 for u in uses if u.applied))
    for use in uses:
        if use.applied:
            state = f"applied on {use.applied} of {use.named} CHM row(s) naming it"
        elif use.named:
            state = f"not applied; the target resolves in the tree ({use.named} CHM row(s) name it)"
        else:
            state = "not applied; no CHM row names it"
        logger.info("  fallback %r -> %s: %s", use.chm_target, use.target, state)


def check_corpus(
    state: CheckState, inputs: CheckInputs, crosswalk: xw.Crosswalk | None, rules: Mapping, layout: Mapping
) -> None:
    if inputs.corpus_file is None:
        logger.info("== corpus: not checked (EXTRACT_CORPUS_FILE not set)")
        return
    state.records = records = read_corpus(inputs.corpus_file, rules)
    mine, expected = len(mine_stratum(records, rules)), rules["sample"]["expected_mine_stratum"]
    logger.info("== corpus: %d records; mine stratum %d (expected %d)", len(records), mine, expected)
    sheet = xw.read_chm_sheet(inputs.ontology_dir / layout["file"], layout)
    compound = xw.compare_compound(records, sheet, rules)
    same = not (compound.only_corpus or compound.only_chm)
    logger.info(
        "  compound values: %d on %d records; equal to CHM's marked rows: %s", compound.values, compound.records, same
    )
    for value in compound.only_corpus:
        logger.info("  compound, not marked by CHM: %r", value)
    for value in compound.only_chm:
        logger.info("  marked by CHM, not compound in the corpus: %r", value)
    if crosswalk is None:
        logger.info("  uncovered values: not checked until the crosswalk's problems are solved")
        return
    found = xw.uncovered(crosswalk, records, rules)
    state.problems += xw.uncovered_problems(found)
    logger.info("  AOAV values neither file covers: %d", sum(len(values) for values in found.values()))


def _holder(units: Sequence[Unit], points: np.ndarray) -> list[str | None]:
    """Per point, the ID of the first unit holding it, None when none does."""
    found: list[str | None] = [None] * len(points)
    for unit in units:
        for index in np.flatnonzero(contains(unit.rings, points)):
            found[index] = found[index] or unit.area_id
    return found


def _reference_province(crosswalk: xw.Crosswalk | None, field_name: str, value: object) -> str:
    if crosswalk is None:
        return "not checked"
    entry = crosswalk.lookup(field_name, value)
    if entry is None:
        return "uncovered"
    return entry.literal or "no reference"


NO_UNIT, NO_DISTRICT = "no unit", "no district"


def _log_pairs(
    what: str, references: Sequence[str], held: Sequence[str], shown: Callable[[str], str], provinces: set[str]
) -> None:
    """The agreement over the records whose crosswalked admin1 is a province, then every disagreeing pair; `held` is
    a province ID or a marker, `shown` how it is written."""
    pairs = Counter(zip(references, held, strict=True))
    same = sum(count for (reference, place), count in pairs.items() if reference == place)
    with_reference = sum(1 for reference in references if reference in provinces)
    logger.info("  crosswalked admin1 equals %s: %d of %d with a reference", what, same, with_reference)
    for (reference, place), count in sorted(pairs.items()):
        if reference != place:
            logger.info("  admin1 %s, point in %s: %d", reference, shown(place), count)


def _in_district(place: str) -> str:
    return place if place == NO_DISTRICT else f"a district of {place}"


def check_points(state: CheckState, crosswalk: xw.Crosswalk | None, rules: Mapping[str, Any]) -> None:
    """Counts only: the crosswalked admin1 against the ADM1 polygon holding the point, and against the owner's
    province of the ADM2 polygon holding it; the points in no province and in no district."""
    if not (state.records and state.provinces):
        logger.info("== record points: not checked (needs the corpus and both boundary files)")
        return
    placed = [r for r in state.records if r.point is not None]
    points = np.array([r.point for r in placed], dtype=float).reshape(-1, 2)
    provinces, districts = _holder(state.provinces, points), _holder(state.districts, points)
    field_name, known = rules["reference"]["province"], {unit.area_id for unit in state.provinces}
    references = [_reference_province(crosswalk, field_name, r.reference.get(field_name)) for r in placed]
    logger.info("== record points: %d with a point, %d without", len(placed), len(state.records) - len(placed))
    logger.info("  points in no province: %d; in no district: %d", provinces.count(None), districts.count(None))
    held = [unit or NO_UNIT for unit in provinces]
    _log_pairs("the province holding the point", references, held, str, known)
    if not state.district_province:
        logger.info("  the owner's province of the district holding the point: not checked (no district table)")
        return
    by_table = [(state.district_province.get(unit) or "none") if unit else NO_DISTRICT for unit in districts]
    _log_pairs("the owner's province of the district holding the point", references, by_table, _in_district, known)


def check_compare(
    state: CheckState, inputs: CheckInputs, concepts: Mapping, ontology_rules: Mapping, exceptions: Sequence
) -> None:
    if inputs.compare_dir is None:
        return
    _, other, problems = read_nodes(inputs.compare_dir, ontology_rules, exceptions, concepts["id_column"])
    state.problems += problems
    try:
        diff = tree_diff(state.nodes, other)
    except RunRefused as refused:
        logger.info("== comparison refused: %s", "; ".join(str(p) for p in refused.problems))
        return
    logger.info("== %s against %s, by stable ID", inputs.compare_dir, inputs.ontology_dir)
    logger.info("  added: %s", ", ".join(diff.added) or "none")
    logger.info("  removed: %s", ", ".join(diff.removed) or "none")
    for stable_id, before, after in diff.relabelled:
        logger.info("  relabelled: %s %r -> %r", stable_id, before, after)
    for stable_id, before, after in diff.moved:
        logger.info("  moved: %s, parent %s -> %s", stable_id, before, after)


def run_check(inputs: CheckInputs, rules: Mapping, ontology_rules: Mapping, exceptions: Sequence) -> int:
    """Every section in turn; 1 when anything would stop a run, else 0."""
    concepts, state = load_concepts_file(inputs.concepts_file), CheckState()
    if not concepts.get("id_column"):
        state.problems.append(Problem("id_column_unset", str(inputs.concepts_file), "name the tree's ID column"))
        return report(state)
    check_tree(state, inputs, concepts, ontology_rules, exceptions)
    check_lists(state, concepts)
    check_gazetteer(state, inputs, rules)
    merged = check_crosswalk(state, inputs, concepts, rules) if state.lists else None
    check_corpus(state, inputs, merged, rules, concepts["chm_crosswalk"])
    check_points(state, merged, rules)
    check_compare(state, inputs, concepts, ontology_rules, exceptions)
    return report(state)


def report(state: CheckState) -> int:
    logger.info("== %d problem(s) that stop a run", len(state.problems))
    for problem in state.problems:
        logger.info("  %s", problem)
    return 1 if state.problems else 0

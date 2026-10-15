# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""`evaluate` (P5b, owner, 2026-10-13): one or more complete runs scored against the reference, `metrics.json` in each.

- **Refused before anything is written** (`RunRefused`): a run not complete, and a run whose workbook hashes differ
  from those of the tree in use, so results from two tree versions are never scored or merged together. The other
  inputs that differ from the run's manifest, the rules file included, are named in `metrics.json` (`inputs_differ`),
  never refused.
- **Per stratum:** the sample's mine and random strata; for `--all` every record, and the mine stratum's condition
  splitting them; the pilot's records alone. Pooled sample figures are not given, since the mine stratum is
  over-sampled on purpose.
- **The reference set** is named: the AOAV fields, the crosswalks' and the corpus's SHA-256, every workbook's, the
  owner's equivalence groups, and the uxo block as shown (`reports.uxo_block`, for the figures). A crosswalk changed
  since the run does not stop it: both SHA-256 are kept.
- **CHM's entries alone** are scored without the owner's extensions and equivalences (`chm_entries`).
- **Reproducibility:** each stored reply is checked again and must give the stored evidence line (`replay`); two runs
  over the same records are compared (`compared_with`): the byte-identical replies, and for the others which reply
  fields and which final values differ on how many records. Field names and counts only, never values or text.
- **The disagreements** are drawn for a sample run only (`disagreements.py`); the owner's two review files are written
  for every run (`review.py`), their row counts in `metrics.json`.

Logs give counts and field names, never a description. Nothing calls the model.
"""

import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from landrelease_llm.extraction import crosswalk as xw
from landrelease_llm.extraction.checks import LEGACY, check_reply
from landrelease_llm.extraction.concepts import Node
from landrelease_llm.extraction.corpus import Record, mine_stratum
from landrelease_llm.extraction.disagreements import draw, group_counts, write_disagreements
from landrelease_llm.extraction.metrics import (
    casualties_by_suicide_attack,
    count_metrics,
    field_metrics,
    id_confusion,
    legacy_by_weapon,
    legacy_metrics,
    place_metrics,
    reference_consistency,
    reference_ids,
    weapon_confusion,
)
from landrelease_llm.extraction.outputs import (
    EVIDENCE,
    FAILED,
    MANIFEST,
    REPLIES,
    evidence_line,
    final_lines,
    read_lines,
    stamped,
    write_json,
)
from landrelease_llm.extraction.pilot import report_nodes
from landrelease_llm.extraction.problems import Problem, refuse_if_any
from landrelease_llm.extraction.review import (
    NO_MATCH_PLACES,
    REVIEW,
    no_match_counts,
    write_no_match_places,
    write_review,
)
from landrelease_llm.extraction.run import ALL, COMPLETE, SAMPLE, now, selection_of
from landrelease_llm.extraction.schema import CONCEPT_FIELDS
from landrelease_llm.extraction.scoring import (
    PROVINCE_FIELD,
    WRONG,
    Item,
    ScoringContext,
    chm_context,
    concept_item,
    record_items,
    scoring_context,
    shown,
)
from landrelease_llm.extraction.setup import Setup, rules_sha256

logger = logging.getLogger("landrelease_llm.extraction.evaluate")

METRICS, DISAGREEMENTS = "metrics.json", "disagreements.csv"
STAMP_KEYS = ("source", "workbooks")


@dataclass(frozen=True)
class RunFiles:
    run_dir: Path
    manifest: Mapping[str, Any]
    lines: Sequence[Mapping[str, Any]]  # the final evidence line per record, in the replies' order


def read_run(run_dir: Path) -> RunFiles:
    manifest = json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))
    return RunFiles(run_dir, manifest, final_lines(run_dir))


def run_problems(setup: Setup, runs: Sequence[RunFiles]) -> list[Problem]:
    """A run not complete; a run whose workbooks differ from the tree in use."""
    problems, now_books = [], dict(setup.workbooks)
    for run in runs:
        name, books = run.manifest["run_id"], dict(run.manifest["workbooks"])
        if run.manifest["status"] != COMPLETE:
            problems.append(Problem("run_incomplete", name, f"status {run.manifest['status']!r}; resume it first"))
        changed = sorted(key for key in books.keys() | now_books.keys() if books.get(key) != now_books.get(key))
        if changed:
            problems.append(Problem("workbooks_differ", name, f"{', '.join(changed)}: not the tree in use"))
    return problems


def strata(manifest: Mapping[str, Any], setup: Setup) -> dict[str, tuple[str, ...]]:
    """The run's records per stratum."""
    selection = manifest["selection"]
    if selection["mode"] == SAMPLE:
        return {"mine": tuple(selection["strata"]["mine"]), "random": tuple(selection["strata"]["random"])}
    ids = selection_of(selection, setup.records)
    if selection["mode"] != ALL:
        return {selection["mode"]: ids}
    mine = set(mine_stratum(setup.records, setup.rules))
    return {"all": ids, "mine": tuple(i for i in ids if i in mine), "other": tuple(i for i in ids if i not in mine)}


def field_names(rules: Mapping[str, Any]) -> list[str]:
    evaluation = rules["evaluation"]
    return [*CONCEPT_FIELDS, LEGACY, PROVINCE_FIELD, *evaluation["counts"], *evaluation["totals"]]


def _metric(name: str, items: Sequence[Item]) -> dict[str, Any]:
    if name == LEGACY:
        return legacy_metrics(items)
    if name in CONCEPT_FIELDS or name == PROVINCE_FIELD:
        return field_metrics(items)
    return count_metrics(items)


def chm_fields(setup: Setup) -> list[str]:
    """The concept fields CHM's sheet maps, by the concepts file's layout."""
    mapped = setup.concepts["chm_crosswalk"]["fields"]
    return [name for name in CONCEPT_FIELDS if setup.rules["reference"][name] in mapped]


@dataclass(frozen=True)
class Scored:
    """A run's items per record and final lines by event ID, with what scoring them needs; `chm_items` the concept
    fields CHM's sheet maps, scored on CHM's entries alone."""

    setup: Setup
    context: ScoringContext
    uxo: Node
    items: Mapping[str, Sequence[Item]]
    lines: Mapping[str, Mapping[str, Any]]
    chm_items: Mapping[str, Sequence[Item]]

    def weapons(self) -> dict[str, str]:
        """Event ID -> the reference weapon type's stable IDs, `none` without one."""
        return {
            event_id: reference_ids(item, self.context)
            for event_id, items in self.items.items()
            for item in items
            if item.field == "weapon_type"
        }


def stratum_metrics(ids: Sequence[str], scored: Scored) -> dict[str, Any]:
    """Every field's figures over one stratum's records, CHM's entries alone, the confusion table and the place."""
    present = [event_id for event_id in ids if event_id in scored.lines]
    items = [item for event_id in present for item in scored.items[event_id]]
    of = {name: [item for item in items if item.field == name] for name in field_names(scored.setup.rules)}
    records = {record.event_id: record for record in scored.setup.records}
    chm_items = [item for event_id in present for item in scored.chm_items[event_id] if item.origin == xw.CHM]
    chm = {name: field_metrics([item for item in chm_items if item.field == name]) for name in chm_fields(scored.setup)}
    return {
        "n": len(present),
        "fields": {name: _metric(name, field_items) for name, field_items in of.items()},
        "chm_entries": chm,
        "weapon_type_confusion": weapon_confusion(of["weapon_type"], scored.context, scored.uxo),
        "target_confusion": id_confusion(of["target"], scored.context),
        "perpetrator_confusion": id_confusion(of["perpetrator"], scored.context),
        "legacy_ordnance_by_weapon_type": legacy_by_weapon(of[LEGACY], scored.weapons()),
        "casualties_by_suicide_attack": casualties_by_suicide_attack(
            items, records, scored.setup.rules["evaluation"]["suicide_attack"]
        ),
        "place": place_metrics([scored.lines[event_id] for event_id in present], records, scored.context),
    }


def _contents(run_dir: Path) -> dict[str, Any]:
    return {line["event_id"]: line["content"] for line in read_lines(run_dir / REPLIES)}


def _reply_fields(first: object, second: object) -> list[str] | None:
    """The top-level fields two replies differ in; None when either is not a JSON object."""
    try:
        a, b = json.loads(str(first)), json.loads(str(second))
    except json.JSONDecodeError:
        return None
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return None
    return sorted(key for key in a.keys() | b.keys() if a.get(key) != b.get(key))


def _values(line: Mapping[str, Any]) -> dict[str, Any]:
    values = {name: entry.get("value") for name, entry in (line.get("fields") or {}).items()}
    return values | {"place": line["place"].get("area_id"), "event_class": line.get("event_class")}


def _value_fields(first: Mapping[str, Any], second: Mapping[str, Any]) -> list[str]:
    a, b = _values(first), _values(second)
    return sorted(key for key in a.keys() | b.keys() if a.get(key) != b.get(key))


def compare_runs(first_dir: Path, second_dir: Path) -> dict[str, Any]:
    """Two runs over the same records: byte-identical replies, the reply fields and final values that differ on how
    many records, and the records failed in one run only. Field names and counts only."""
    first, second = _contents(first_dir), _contents(second_dir)
    common = sorted(first.keys() & second.keys())
    differing = [event_id for event_id in common if first[event_id] != second[event_id]]
    reply_fields = [_reply_fields(first[event_id], second[event_id]) for event_id in differing]
    lines = [{line["event_id"]: line for line in final_lines(d)} for d in (first_dir, second_dir)]
    pairs = [(lines[0][event_id], lines[1][event_id]) for event_id in common]
    same_status = [(a, b) for a, b in pairs if a["status"] == b["status"]]
    names = [json.loads((d / MANIFEST).read_text(encoding="utf-8"))["run_id"] for d in (first_dir, second_dir)]
    return {
        "runs": names,
        "records": len(common),
        "byte_identical": len(common) - len(differing),
        "reply_fields_differ": dict(sorted(Counter(f for found in reply_fields if found for f in found).items())),
        "reply_not_json": sum(1 for found in reply_fields if found is None),
        "values_differ": dict(sorted(Counter(f for a, b in same_status for f in _value_fields(a, b)).items())),
        "status_differs": len(pairs) - len(same_status),
    }


def _reproduced(
    setup: Setup, reply: Mapping[str, Any], stored: Mapping[str, Any], record: Record | None, identifier: str
) -> bool:
    """Whether the stored reply, checked again, gives the stored evidence line; a failed record's line holds only its
    status and error class, which must match."""
    if reply["error"]:
        return stored.get("status") == FAILED and stored.get("error") == reply["error"]
    try:
        parsed = setup.reply_model.model_validate_json(reply["content"])
    except ValidationError:
        return False
    if record is None:
        return False
    again = evidence_line(record.event_id, identifier, check_reply(parsed, record.description, setup.context))
    before = {key: value for key, value in stored.items() if key not in STAMP_KEYS}
    return json.loads(json.dumps(again)) == before


def replay(setup: Setup, run: RunFiles) -> dict[str, Any]:
    """Each record's stored reply checked again against its stored evidence line, the last of each."""
    replies = {line["event_id"]: line for line in read_lines(run.run_dir / REPLIES)}
    stored = {line["event_id"]: line for line in read_lines(run.run_dir / EVIDENCE)}
    identifier, records = run.manifest["run_id"], {record.event_id: record for record in setup.records}
    differ = [
        key
        for key, reply in replies.items()
        if not _reproduced(setup, reply, stored.get(key, {}), records.get(key), identifier)
    ]
    return {"records": len(replies), "reproduced": len(replies) - len(differ), "differ": differ}


def reference_set(setup: Setup, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The reference as scored now; `run_crosswalk_sha256` and `run_rules_sha256` the owner's crosswalk and the rules
    file the run was made with."""
    evaluation, layout = setup.rules["evaluation"], setup.concepts["chm_crosswalk"]
    return {
        "fields": {**setup.rules["reference"], **evaluation["counts"], **evaluation["totals"]},
        "crosswalk_sha256": setup.hashes["crosswalk"],
        "run_crosswalk_sha256": (manifest.get("inputs") or {}).get("crosswalk"),
        "rules_sha256": rules_sha256(setup.rules),
        "run_rules_sha256": (manifest.get("inputs") or {}).get("rules"),
        "equivalent": [[setup.nodes[node].stable_id for node in group] for group in setup.crosswalk.groups],
        "chm_crosswalk": {
            "file": layout["file"],
            "sheet": layout["sheet"],
            "sha256": setup.workbooks.get(layout["file"]),
        },
        "corpus_sha256": setup.hashes["corpus"],
        "districts_sha256": setup.hashes["districts"],
    }


def scored_run(setup: Setup, context: ScoringContext, uxo: Node, run: RunFiles) -> Scored:
    records = {record.event_id: record for record in setup.records}
    items = {line["event_id"]: record_items(line, records[line["event_id"]], context) for line in run.lines}
    chm, fields = chm_context(context), chm_fields(setup)
    chm_items = {
        line["event_id"]: [concept_item(line, records[line["event_id"]], name, chm) for name in fields]
        for line in run.lines
    }
    return Scored(setup, context, uxo, items, {line["event_id"]: line for line in run.lines}, chm_items)


def run_metrics(scored: Scored, run: RunFiles, revision: str) -> dict[str, Any]:
    """Every figure of one run but the comparisons and the disagreements."""
    setup, manifest = scored.setup, run.manifest
    inputs, now_hashes = manifest.get("inputs") or {}, {**setup.hashes, "rules": rules_sha256(setup.rules)}
    differ = sorted(key for key, sha in now_hashes.items() if key != "workbooks" and inputs.get(key) != sha)
    return {
        "run_id": manifest["run_id"],
        "code_revision": revision,
        "run_code_revision": manifest["code_revision"],
        "evaluated": now(),
        "selection": manifest["selection"]["mode"],
        "reference": {**reference_set(setup, manifest), "reports": {"uxo_block": shown(scored.uxo)}},
        "inputs_differ": differ,
        "strata": {name: stratum_metrics(ids, scored) for name, ids in strata(manifest, setup).items()},
        "corpus": {"reference_consistency": reference_consistency(setup.records, scored.context)},
        "replay": replay(setup, run),
        "compared_with": [],
        "disagreements": None,
        "owner_files": None,
    }


def owner_files(scored: Scored, run: RunFiles) -> dict[str, int]:
    """`review.csv` and `no_match_places.csv` into the run directory; their row counts."""
    setup = scored.setup
    attribution = (setup.source, setup.workbooks)
    items = [item for items in scored.items.values() for item in items]
    run_strata = strata(run.manifest, setup)
    reviewed = write_review(run.run_dir / REVIEW, items, run_strata, scored.weapons(), attribution)
    counts = no_match_counts(run.lines, setup.context.gazetteer)
    return {
        REVIEW: reviewed,
        NO_MATCH_PLACES: write_no_match_places(run.run_dir / NO_MATCH_PLACES, counts, attribution),
    }


def disagreements(scored: Scored, run: RunFiles) -> dict[str, Any]:
    """The draw from every disagreement of a sample run, written to `disagreements.csv`; what was drawn per field."""
    settings = scored.setup.rules["evaluation"]["disagreements"]
    candidates = [item for items in scored.items.values() for item in items if item.outcome == WRONG]
    drawn = draw(candidates, settings["fields"], settings["size"], settings["per_field_min"], settings["seed"])
    path = run.run_dir / DISAGREEMENTS
    write_disagreements(path, drawn, run.manifest["run_id"], scored.setup.source, scored.setup.workbooks)
    return {"seed": settings["seed"], "candidates": len(candidates), "drawn": group_counts(drawn, settings["fields"])}


def evaluate(setup: Setup, run_dirs: Sequence[Path], revision: str) -> list[Path]:
    """`metrics.json` in every run directory, a sample run's `disagreements.csv`; refused before anything is written."""
    runs = [read_run(run_dir) for run_dir in run_dirs]
    refuse_if_any(run_problems(setup, runs))
    uxo, _ = report_nodes(setup)
    context = scoring_context(setup)
    for run in runs:
        scored = scored_run(setup, context, uxo, run)
        metrics = run_metrics(scored, run, revision)
        comparisons = (compare_runs(run.run_dir, other.run_dir) for other in runs if other is not run)
        metrics["compared_with"] = [comparison for comparison in comparisons if comparison["records"]]
        if run.manifest["selection"]["mode"] == SAMPLE:
            metrics["disagreements"] = disagreements(scored, run)
        metrics["owner_files"] = owner_files(scored, run)
        write_json(run.run_dir / METRICS, stamped(metrics, setup.source, setup.workbooks))
        log_metrics(metrics)
    return [run.run_dir for run in runs]


def log_metrics(metrics: Mapping[str, Any]) -> None:
    """Per stratum and field, the accuracy and its n; the replay and the comparisons. Counts and names only."""
    logger.info("evaluated %s (%s)", metrics["run_id"], metrics["selection"])
    for name, stratum in metrics["strata"].items():
        logger.info("  stratum %s: %d records", name, stratum["n"])
        for field_name, figures in stratum["fields"].items():
            logger.info("    %s: accuracy %s over %d", field_name, figures["accuracy"], figures["scored"])
    replayed = metrics["replay"]
    logger.info("  stored replies reproduce %d of %d records", replayed["reproduced"], replayed["records"])
    for comparison in metrics["compared_with"]:
        logger.info(
            "  against %s: %d of %d byte-identical; reply fields differ %s; values differ %s",
            comparison["runs"][1],
            comparison["byte_identical"],
            comparison["records"],
            comparison["reply_fields_differ"],
            comparison["values_differ"],
        )

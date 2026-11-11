# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""What a run reads, prepared once before the model is asked anything (P5b, owner, 2026-10-13).

The tree with both IDs and the concept lists; the gazetteer with the owner's district table; the corpus; CHM's
crosswalk and the owner's merged; the checks' settings, the reply schema and the prompt's fixed part; and the SHA-256
of every input file. **Anything the check command lists as stopping a run refuses here** (`RunRefused`): a named
node missing or relabelled, a list node without a stable ID, a crosswalk entry that does not resolve, an extension
or an equivalence group the owner's file gets wrong, a value in both files, an AOAV value neither file covers, a
province alias or district table problem.

The reference fields are read here only to check that every AOAV value is covered; nothing of them reaches the model
or the gazetteer. Nothing is written and nothing connects to Ollama.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from landrelease_llm import limits
from landrelease_llm.extraction import crosswalk as xw
from landrelease_llm.extraction.check import read_nodes
from landrelease_llm.extraction.checks import CheckContext, check_context
from landrelease_llm.extraction.concepts import ConceptList, Node, concept_lists, load_concepts_file
from landrelease_llm.extraction.corpus import Record, read_corpus
from landrelease_llm.extraction.gazetteer import (
    ADM1,
    ADM2,
    Gazetteer,
    Unit,
    build_gazetteer,
    read_district_table,
    read_units,
)
from landrelease_llm.extraction.names import NameRules
from landrelease_llm.extraction.numbers import NumberRules
from landrelease_llm.extraction.problems import Problem, refuse_if_any
from landrelease_llm.extraction.prompt import fixed_part
from landrelease_llm.extraction.schema import reply_model

WORKBOOK_GLOB, LOCK_PREFIX = "*.xlsx", "~$"  # Excel's lock files are no workbooks


@dataclass(frozen=True)
class RunInputs:
    ontology_dir: Path
    concepts_file: Path
    crosswalk_file: Path
    corpus_file: Path
    adm1_file: Path
    adm2_file: Path
    districts_file: Path
    output_dir: Path


@dataclass(frozen=True)
class Setup:
    """`hashes`: the SHA-256 of every input file but the rules, which a run hashes as it uses them."""

    inputs: RunInputs
    rules: Mapping[str, Any]
    concepts: Mapping[str, Any]
    nodes: Mapping[str, Node]
    records: tuple[Record, ...]
    crosswalk: xw.Crosswalk
    context: CheckContext
    reply_model: type[BaseModel]
    fixed: str
    hashes: Mapping[str, Any]

    @property
    def workbooks(self) -> Mapping[str, str]:
        return self.hashes["workbooks"]

    @property
    def source(self) -> str:
        return self.rules["attribution"]


def sha256_file(path: Path, cap: int) -> str:
    """The file's SHA-256, refused over `cap` bytes before anything is read, then hashed in chunks."""
    limits.refuse_large(path, cap)
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def rules_sha256(rules: Mapping[str, Any]) -> str:
    """The SHA-256 of the rules as used, keys sorted: the rules file's content, with any change a run makes to it."""
    return hashlib.sha256(json.dumps(rules, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def input_hashes(inputs: RunInputs) -> dict[str, Any]:
    """Every input file's SHA-256; the workbooks as file name -> SHA-256, every workbook in the ontology directory."""
    books = sorted(p for p in inputs.ontology_dir.glob(WORKBOOK_GLOB) if not p.name.startswith(LOCK_PREFIX))
    return {
        "corpus": sha256_file(inputs.corpus_file, limits.GEOJSON_MAX_BYTES),
        "workbooks": {path.name: sha256_file(path, limits.XLSX_MAX_BYTES) for path in books},
        "adm1": sha256_file(inputs.adm1_file, limits.GEOJSON_MAX_BYTES),
        "adm2": sha256_file(inputs.adm2_file, limits.GEOJSON_MAX_BYTES),
        "districts": sha256_file(inputs.districts_file, limits.JSON_MAX_BYTES),
        "crosswalk": sha256_file(inputs.crosswalk_file, limits.JSON_MAX_BYTES),
        "concepts": sha256_file(inputs.concepts_file, limits.JSON_MAX_BYTES),
    }


def _concepts(
    inputs: RunInputs, concepts: Mapping[str, Any], ontology_rules: Mapping[str, Any], exceptions: Sequence
) -> tuple[dict[str, Node], dict[str, ConceptList]]:
    if not concepts.get("id_column"):
        refuse_if_any([Problem("id_column_unset", str(inputs.concepts_file), "name the tree's ID column")])
    _, nodes, problems = read_nodes(inputs.ontology_dir, ontology_rules, exceptions, concepts["id_column"])
    refuse_if_any(problems)
    return nodes, concept_lists(concepts, nodes)


def _gazetteer(inputs: RunInputs, rules: Mapping[str, Any]) -> tuple[list[Unit], Gazetteer]:
    names = NameRules.from_rules(rules)
    provinces, districts = read_units(inputs.adm1_file, ADM1, rules), read_units(inputs.adm2_file, ADM2, rules)
    table = read_district_table(inputs.districts_file)
    aliases = rules["province_aliases"][rules["country"]]
    return provinces, build_gazetteer(districts, provinces, aliases, table, names)


def _crosswalk(
    inputs: RunInputs,
    concepts: Mapping[str, Any],
    rules: Mapping[str, Any],
    nodes: Mapping[str, Node],
    lists: Mapping[str, ConceptList],
    provinces: Sequence[Unit],
    records: Sequence[Record],
) -> xw.Crosswalk:
    """CHM's crosswalk and the owner's, merged; refused on any problem and on any AOAV value neither covers."""
    layout = concepts["chm_crosswalk"]
    sheet = xw.read_chm_sheet(inputs.ontology_dir / layout["file"], layout)
    owner = xw.read_owner_crosswalk(inputs.crosswalk_file)
    scopes = {aoav: lists[name].nodes for name, aoav in rules["reference"].items() if name in lists}
    chm, _, problems = xw.chm_entries(sheet, layout, nodes, scopes, owner)
    province_ids = (rules["reference"]["province"], {unit.area_id for unit in provinces})
    mine, owner_problems = xw.owner_entries(owner, nodes, province_ids)
    merged, merge_problems = xw.merge(chm, mine)
    actors = [node for name in xw.EQUIVALENT_FIELDS for node in lists[name].nodes]
    merged.groups, group_problems = xw.equivalence_groups(owner, nodes, actors)
    refuse_if_any(problems + owner_problems + merge_problems + group_problems)
    refuse_if_any(xw.uncovered_problems(xw.uncovered(merged, records, rules)))
    return merged


def prepare(
    inputs: RunInputs, rules: Mapping[str, Any], ontology_rules: Mapping[str, Any], exceptions: Sequence
) -> Setup:
    """Everything a run reads, checked; `RunRefused` with every problem of the first part that has any."""
    concepts = load_concepts_file(inputs.concepts_file)
    nodes, lists = _concepts(inputs, concepts, ontology_rules, exceptions)
    provinces, gazetteer = _gazetteer(inputs, rules)
    records = tuple(read_corpus(inputs.corpus_file, rules))
    crosswalk = _crosswalk(inputs, concepts, rules, nodes, lists, provinces, records)
    context = check_context(concepts, nodes, lists, NumberRules.from_rules(rules), gazetteer)
    return Setup(
        inputs=inputs,
        rules=rules,
        concepts=concepts,
        nodes=nodes,
        records=records,
        crosswalk=crosswalk,
        context=context,
        reply_model=reply_model(lists),
        fixed=fixed_part(lists, context.activation_scope),
        hashes=input_hashes(inputs),
    )

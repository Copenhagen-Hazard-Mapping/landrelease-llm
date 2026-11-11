# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The ontology's nodes with both IDs, and the concept lists the model chooses from (P5b, owner, 2026-10-13).

- **Two IDs.** The reader (`ontology.importer.load_ontology`) makes P2's interim IDs (`scheme:node name`) and keeps no
  stable ID. CHM's stable ID is read here from the same IKMAA sheets, from the ID column the owner's concepts file
  names, and joined to the node by name: exact, since two nodes with one interim ID stop the reader. A stable ID used
  twice is a problem.
- **The owner's concepts file** (`EXTRACT_CONCEPTS_FILE`, outside the repository) names every node it uses by stable
  ID with its expected label: the lists' roots, the excluded nodes, explicit nodes, the activation scope and the
  event-class nodes. A stable ID missing from the tree, or a label other than the expected one, stops the run; the
  owner's OK to a new label is updating the file. No CHM node ID or label is in the repository.
- **A list** is a root with every node below it, minus the excluded nodes and everything below them, or explicit
  nodes; inner nodes included. A list node without a stable ID stops the run. One list may serve several fields.
- **The comparison of two trees** by stable ID: added, removed, relabelled, moved (another parent).

Nothing is written; no description is printed or logged.
"""

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from landrelease_llm import limits
from landrelease_llm.extraction.problems import Problem, refuse_if_any
from landrelease_llm.ontology.importer import Ontology
from landrelease_llm.ontology.workbook import Workbook


@dataclass(frozen=True)
class Node:
    """An ontology node; `stable_id` None where the tree has none, `description` None without a short description."""

    interim_id: str
    stable_id: str | None
    label: str
    scheme: str
    path: tuple[str, ...]
    parent_interim_id: str | None
    description: str | None


@dataclass(frozen=True)
class ConceptList:
    name: str
    nodes: tuple[Node, ...]  # in tree order

    @property
    def stable_ids(self) -> tuple[str, ...]:
        return tuple(node.stable_id for node in self.nodes if node.stable_id)


@dataclass(frozen=True)
class TreeDiff:
    added: tuple[str, ...]
    removed: tuple[str, ...]
    relabelled: tuple[tuple[str, str, str], ...]  # stable ID, old label, new label
    moved: tuple[tuple[str, str | None, str | None], ...]  # stable ID, old parent, new parent (stable IDs)


def load_concepts_file(path: Path) -> dict[str, Any]:
    """The owner's concepts file, JSON."""
    limits.refuse_large(path, limits.JSON_MAX_BYTES)
    return json.loads(path.read_text(encoding="utf-8"))


def _filled(value: object) -> bool:
    return value is not None and str(value).strip() != ""


def _sheet_ids(
    rows: Sequence[Mapping[str, object]], levels: int, scheme: str, id_column: str
) -> Iterator[tuple[str, str]]:
    """(interim ID, stable ID) for every node row with a filled ID cell; a node row has exactly one level filled."""
    for row in rows:
        names = [str(cell).strip() for cell in (row.get(f"Level {n}") for n in range(1, levels + 1)) if _filled(cell)]
        if len(names) == 1 and _filled(row.get(id_column)):
            yield f"{scheme}:{names[0]}", str(row[id_column]).strip()


def read_stable_ids(
    book: Workbook, ontology_rules: Mapping[str, Any], id_column: str
) -> tuple[dict[str, str], list[Problem]]:
    """Interim ID -> stable ID for every IKMAA node row with a filled ID cell; a stable ID used twice is a problem."""
    found: dict[str, str] = {}
    seen: dict[str, str] = {}
    problems = []
    pairs = (
        pair
        for sheet, rule in ontology_rules["ikmaa_trees"].items()
        for pair in _sheet_ids(book.sheets.get(sheet, []), rule["levels"], rule["scheme"], id_column)
    )
    for interim, stable in pairs:
        if stable in seen:
            problems.append(Problem("stable_id_repeated", stable, f"{seen[stable]} and {interim}"))
        seen[stable], found[interim] = interim, stable
    return found, problems


def nodes_of(ontology: Ontology, stable_ids: Mapping[str, str]) -> dict[str, Node]:
    """Every concept of the ontology as a node, by interim ID."""
    descriptions = {d.concept_id: d.definition for part in ontology.parts for d in part.definitions}
    return {
        c.id: Node(c.id, stable_ids.get(c.id), c.pref_label, c.scheme_id, c.path, c.parent_id, descriptions.get(c.id))
        for part in ontology.parts
        for c in part.concepts
    }


def by_stable_id(nodes: Mapping[str, Node]) -> dict[str, Node]:
    return {node.stable_id: node for node in nodes.values() if node.stable_id}


def _named(value: object) -> Iterator[Mapping[str, Any]]:
    """Every `{"stable_id": ..., "label": ...}` anywhere in `value`."""
    if isinstance(value, Mapping):
        if "stable_id" in value and "label" in value:
            yield value
        for inner in value.values():
            yield from _named(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _named(inner)


def named_node_problems(concepts_file: Mapping[str, Any], nodes: Mapping[str, Node]) -> list[Problem]:
    """Every node the concepts file names: missing from the tree, or with another label."""
    index, problems = by_stable_id(nodes), []
    for named in _named({k: v for k, v in concepts_file.items() if k != "chm_crosswalk"}):
        node = index.get(named["stable_id"])
        if node is None:
            problems.append(Problem("stable_id_missing", named["stable_id"], f"expected label {named['label']!r}"))
        elif node.label != named["label"]:
            problems.append(Problem("label_changed", named["stable_id"], f"{named['label']!r} is now {node.label!r}"))
    return problems


def at_or_below(node: Node, ancestor: Node) -> bool:
    """`node` is `ancestor` or lies below it in the same tree."""
    depth = len(ancestor.path)
    return node.scheme == ancestor.scheme and node.path[:depth] == ancestor.path


def _members(spec: Mapping[str, Any], nodes: Mapping[str, Node]) -> list[Node]:
    index = by_stable_id(nodes)
    if "nodes" in spec:
        return [index[named["stable_id"]] for named in spec["nodes"]]
    root = index[spec["root"]["stable_id"]]
    excluded = [index[named["stable_id"]] for named in spec.get("exclude", [])]
    below = [n for n in nodes.values() if at_or_below(n, root) and not any(at_or_below(n, e) for e in excluded)]
    return sorted(below, key=lambda node: node.path)


def concept_lists(concepts_file: Mapping[str, Any], nodes: Mapping[str, Node]) -> dict[str, ConceptList]:
    """Field name -> its list; refused on a named-node problem or a list node without a stable ID."""
    refuse_if_any(named_node_problems(concepts_file, nodes))
    result, problems = {}, []
    for name, spec in concepts_file["lists"].items():
        members = _members(spec, nodes)
        problems += [Problem("stable_id_absent", n.interim_id, f"in list {name!r}") for n in members if not n.stable_id]
        for field in spec.get("used_by", [name]):
            result[field] = ConceptList(name, tuple(members))
    refuse_if_any(problems)
    return result


def tree_diff(old: Mapping[str, Node], new: Mapping[str, Node]) -> TreeDiff:
    """The differences by stable ID; refused when either tree has no stable ID at all."""
    before, after = by_stable_id(old), by_stable_id(new)
    refuse_if_any(
        Problem("no_stable_ids", side, "the tree has no ID column to compare by")
        for side, index in (("first tree", before), ("second tree", after))
        if not index
    )

    def parent(index: Mapping[str, Node], nodes: Mapping[str, Node], key: str) -> str | None:
        upper = nodes.get(index[key].parent_interim_id or "")
        return upper.stable_id if upper else None

    common = sorted(before.keys() & after.keys())
    return TreeDiff(
        added=tuple(sorted(after.keys() - before.keys())),
        removed=tuple(sorted(before.keys() - after.keys())),
        relabelled=tuple((k, before[k].label, after[k].label) for k in common if before[k].label != after[k].label),
        moved=tuple(
            (k, parent(before, old, k), parent(after, new, k))
            for k in common
            if parent(before, old, k) != parent(after, new, k)
        ),
    )

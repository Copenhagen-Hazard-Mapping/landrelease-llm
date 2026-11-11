# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Turn the rows of CHM's ontology workbooks into concepts, labels, facets and definitions.

Pure: rows in, dataclasses out — no file, no database. A row is a mapping from its sheet's header
to the cell value (`workbook.read_workbook`). What a sheet means — scheme, kinds, grouping nodes,
columns, language — comes from the rules (`ontology.json`, private: `PRIVATE_RULES_DIR`); irregular rows from the
exceptions (`exceptions.json`, private rules). CHM's label types are passed through, never listed here.

IDs are **interim** (owner, 2026-09-29): IKMAA scheme plus node name, LandMine scheme plus the
normalised tree path; every concept carries `attrs["interim_id"] = True`.

Deliberately not here: which labels may tag (P2 group 3), reading files, writing to a database.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

Row = Mapping[str, object]
PATH_SEPARATOR = "|"
PREF = "pref"


class OntologyRowError(ValueError):
    """A row the import cannot read without guessing; the import stops."""


@dataclass(frozen=True)
class Concept:
    id: str
    scheme_id: str
    kind: str
    pref_label: str
    path: tuple[str, ...]
    parent_id: str | None
    source_url: str | None = None
    confidence: str | None = None
    attrs: dict[str, object] = field(default_factory=dict)

    @property
    def depth(self) -> int:
        return len(self.path)


@dataclass(frozen=True)
class Label:
    concept_id: str
    label: str
    label_norm: str
    lang: str
    label_type: str
    source_url: str | None = None
    confidence: str | None = None


@dataclass(frozen=True)
class Facet:
    concept_id: str
    facet: str
    value: str


@dataclass(frozen=True)
class Definition:
    concept_id: str
    lang: str
    definition: str


@dataclass
class Parsed:
    """One sheet's result. `skipped` counts rows without any level; `issues` are for the report."""

    concepts: list[Concept]
    labels: list[Label]
    facets: list[Facet] = field(default_factory=list)
    definitions: list[Definition] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    skipped: int = 0


def normalise(text: str) -> str:
    """Case-folded, hyphens and underscores read as spaces, runs of whitespace as one space."""
    return re.sub(r"\s+", " ", re.sub(r"[-_]", " ", text.casefold())).strip()


def _filled(value: object) -> bool:
    return value is not None and str(value).strip() != ""


def _text(row: Row, column: str | None) -> str | None:
    value = row.get(column) if column else None
    return str(value).strip() if _filled(value) else None


def _levels(row: Row, levels: int) -> list[tuple[int, str]]:
    """The filled level columns of a row, as (level, name)."""
    return [(n, str(row[f"Level {n}"]).strip()) for n in range(1, levels + 1) if _filled(row.get(f"Level {n}"))]


def _descend(path: list[str], level: int, name: str) -> list[str]:
    if level - 1 > len(path):
        raise OntologyRowError(f"node {name!r} at Level {level} has no parent at Level {level - 1}")
    return [*path[: level - 1], name]


def _describe(values: Sequence[tuple[int, str]]) -> str:
    return " / ".join(repr(name) for _, name in values)


def _matching(values: list[tuple[int, str]], exceptions: Sequence[Mapping]) -> int | None:
    as_columns = {f"Level {n}": name for n, name in values}
    return next((i for i, exc in enumerate(exceptions) if exc["levels"] == as_columns), None)


def _tree_paths(
    rows: Sequence[Row], levels: int, exceptions: Sequence[Mapping]
) -> tuple[list[tuple[Row, tuple[str, ...]]], int, list[str]]:
    """Each node's row and path, rows without a level counted, exception rows resolved.

    One node per row; its parent is the nearest earlier node one level up. A row with two levels
    filled is read only through an exception naming both values; any other stops the import.
    """
    own = {values[0] for row in rows if len(values := _levels(row, levels)) == 1}
    nodes: list[tuple[Row, tuple[str, ...]]] = []
    path: list[str] = []
    skipped, issues, used = 0, [], set()
    for row in rows:
        values = _levels(row, levels)
        if not values:
            skipped += 1
            continue
        if len(values) == 1:
            path = _descend(path, *values[0])
            nodes.append((row, tuple(path)))
            continue
        index = _matching(values, exceptions)
        if index is None or len(values) != 2:
            found = ", ".join(f"Level {n} = {name!r}" for n, name in values)
            raise OntologyRowError(f"a row has more than one level filled and no exception covers it: {found}")
        used.add(index)
        upper, lower = values
        path = _descend(path, *upper)
        if upper in own:
            issues.append(f"exception applied: {_describe(values)} read as one node under the existing {upper[1]!r}")
        else:
            nodes.append(({}, tuple(path)))
            issues.append(f"exception applied: {_describe(values)} read as two nodes")
        path = _descend(path, *lower)
        nodes.append((row, tuple(path)))
    for index, exc in enumerate(exceptions):
        if index not in used:
            issues.append(f"exception matched no row: {_describe(list(enumerate(exc['levels'].values())))}")
    return nodes, skipped, issues


def _unique(concepts: list[Concept]) -> list[Concept]:
    seen: set[str] = set()
    for concept in concepts:
        if concept.id in seen:
            raise OntologyRowError(f"two nodes would share the interim ID {concept.id!r}")
        seen.add(concept.id)
    return concepts


def _pref_labels(concepts: list[Concept], lang: str) -> list[Label]:
    return [Label(c.id, c.pref_label, normalise(c.pref_label), lang, PREF) for c in concepts]


def parse_ikmaa_tree(sheet: str, rows: Sequence[Row], rule: Mapping, lang: str) -> Parsed:
    """One IKMAA tree: ID `scheme:name`; the root and the rule's grouping nodes are `grouping`."""
    scheme = rule["scheme"]
    nodes, skipped, issues = _tree_paths(rows, rule["levels"], [])
    concepts, definitions = [], []
    for row, path in nodes:
        grouping = len(path) == 1 or path[-1] in rule["grouping"]
        parent = f"{scheme}:{path[-2]}" if len(path) > 1 else None
        concept = Concept(
            f"{scheme}:{path[-1]}",
            scheme,
            "grouping" if grouping else rule["kind"],
            path[-1],
            path,
            parent,
            attrs={"interim_id": True},
        )
        concepts.append(concept)
        description = _text(row, rule["description_column"])
        if description:
            definitions.append(Definition(concept.id, lang, description))
    concepts = _unique(concepts)
    return Parsed(concepts, _pref_labels(concepts, lang), [], definitions, issues, skipped)


def _mine_id(scheme: str, path: tuple[str, ...]) -> str:
    return f"{scheme}:" + PATH_SEPARATOR.join(normalise(part) for part in path)


def _facets(concept_id: str, row: Row, columns: Sequence[str]) -> list[Facet]:
    facets = []
    for column in columns:
        for value in (_text(row, column) or "").split(";"):
            if value.strip():
                facets.append(Facet(concept_id, column, value.strip()))
    return facets


def parse_landmine(rows: Sequence[Row], rule: Mapping, exceptions: Sequence[Mapping], lang: str) -> Parsed:
    """The LandMine tree: ID scheme plus normalised path; the deepest level is `leaf_kind`."""
    scheme = rule["scheme"]
    nodes, skipped, issues = _tree_paths(rows, rule["levels"], exceptions)
    concepts, facets = [], []
    for row, path in nodes:
        attrs: dict[str, object] = {"interim_id": True}
        attrs.update({key: text for column, key in rule["attrs_columns"].items() if (text := _text(row, column))})
        concept = Concept(
            _mine_id(scheme, path),
            scheme,
            rule["leaf_kind"] if len(path) == rule["levels"] else rule["class_kind"],
            path[-1],
            path,
            _mine_id(scheme, path[:-1]) if len(path) > 1 else None,
            _text(row, rule["source_url_column"]),
            _text(row, rule["confidence_column"]),
            attrs,
        )
        concepts.append(concept)
        facets += _facets(concept.id, row, rule["facet_columns"])
    concepts = _unique(concepts)
    return Parsed(concepts, _pref_labels(concepts, lang), facets, [], issues, skipped)


def _disagreements(row: Row, concept: Concept, facets: Mapping[str, set[str]], rule: Mapping, name: str) -> list[str]:
    """The synonym row's copies of tree columns that differ from the tree, as report lines."""
    found = []
    for column, index in rule["path_columns"].items():
        value, tree = _text(row, column), concept.path[index] if index < concept.depth else None
        if value is not None and value != tree:
            found.append(f"synonym row of {name!r}: {column!r} is {value!r}, the tree says {tree!r}")
    for column, facet in rule["facet_columns"].items():
        value, tree = _text(row, column), facets.get(facet, set())
        if value is not None and {v.strip() for v in value.split(";") if v.strip()} != tree:
            found.append(f"synonym row of {name!r}: {column!r} is {value!r}, the tree says {'; '.join(sorted(tree))!r}")
    return found


def _by_name(concepts: Sequence[Concept], kind: str, key: Callable[[str], str]) -> dict[str, list[Concept]]:
    """Concepts of `kind` by `key(pref label)`; a name may map to several."""
    by_name: dict[str, list[Concept]] = {}
    for concept in concepts:
        if concept.kind == kind:
            by_name.setdefault(key(concept.pref_label), []).append(concept)
    return by_name


def _facet_sets(facets: Sequence[Facet]) -> dict[str, dict[str, set[str]]]:
    """Facet values per concept and facet."""
    sets: dict[str, dict[str, set[str]]] = {}
    for f in facets:
        sets.setdefault(f.concept_id, {}).setdefault(f.facet, set()).add(f.value)
    return sets


def attach_synonyms(parsed: Parsed, rows: Sequence[Row], rule: Mapping, lang: str) -> Parsed:
    """Attach synonym rows to concepts of `match_kind` through their canonical name.

    The name is matched exactly first; only a name with no exact match is compared normalised
    (owner, 2026-09-29, G5.1). A canonical name matching no concept or several is reported, never
    guessed. A label equal to
    the concept's pref label once normalised is not stored again; a second label normalising to
    one already attached is reported and kept once. The label type is CHM's value, unchanged.
    """
    exact = _by_name(parsed.concepts, rule["match_kind"], str.strip)
    by_name = _by_name(parsed.concepts, rule["match_kind"], normalise)
    facets = _facet_sets(parsed.facets)
    labels, issues = list(parsed.labels), list(parsed.issues)
    attached = {(lb.concept_id, lb.label_norm): lb.label for lb in labels}
    for row in rows:
        name, label = _text(row, rule["canonical"]) or "", _text(row, rule["label"]) or ""
        matches = exact.get(name) or by_name.get(normalise(name), [])
        if len(matches) != 1:
            count = "no concept" if not matches else f"{len(matches)} concepts"
            issues.append(f"canonical name {name!r} matches {count}; its synonym {label!r} is not attached")
            continue
        concept = matches[0]
        issues += _disagreements(row, concept, facets.get(concept.id, {}), rule, name)
        key = (concept.id, normalise(label))
        if key[1] == normalise(concept.pref_label):
            continue
        if key in attached:
            issues.append(f"label {label!r} of {concept.id!r} repeats {attached[key]!r} once normalised")
            continue
        attached[key] = label
        labels.append(
            Label(
                concept.id,
                label,
                key[1],
                lang,
                _text(row, rule["type"]) or "",
                _text(row, rule["source_url"]),
                _text(row, rule["confidence"]),
            )
        )
    return Parsed(parsed.concepts, labels, parsed.facets, parsed.definitions, issues, parsed.skipped)

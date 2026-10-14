# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The crosswalk from AOAV's values to the reference answers (P5b, owner, 2026-10-13).

- **CHM's sheet.** Its layout (file, sheet, header marker, columns, compound mark, and how each AOAV attribute names
  its target) comes from the owner's concepts file, not from code. The header row is the first whose first filled
  cell is the marker; columns before it may be empty. An attribute name in the marker's column holds for the rows
  below it until the next; every other column is found by its header. A target is a tree
  path in the level columns (resolved to the node with that path) or comma-separated node labels in the column after
  the values column (resolved within the field's list's tree). Values match after collapsing white space, case kept.
- **Gaps:** a CHM row with an empty target, or marked as a compound row, is a gap, not an entry.
- **The owner's file** (`EXTRACT_CROSSWALK_FILE`): entries by AOAV value, or by `match` `null` or `filled`; a target
  is a stable ID with its expected label, `no_reference`, or a literal (yes, no, a province ID). Fallbacks for CHM
  targets that do not resolve, keyed by CHM's label: a node, or `no_reference`, which drops that target; an entry left
  with none is `no_reference`.
- **Refusals:** a CHM target that does not resolve and has no fallback; an owner target missing or relabelled; a value
  in both files; a value repeated with other targets; an AOAV value covered by neither file (`uncovered`).

Every entry records its origin, `chm` or `owner`. The compound values are those containing the separator; the
comparison with CHM's marked rows is reported, never refused. Nothing scores here: that is the evaluation's.
"""

import hashlib
import io
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openpyxl

from landrelease_llm.extraction.concepts import Node, by_stable_id
from landrelease_llm.extraction.corpus import Record
from landrelease_llm.extraction.problems import Problem

NO_REFERENCE = "no_reference"
CHM, OWNER = "chm", "owner"
MATCH_NULL, MATCH_FILLED = "<null>", "<filled>"
MATCHES = {"null": MATCH_NULL, "filled": MATCH_FILLED}
PATH, LABEL = "path", "label"


def collapse(text: object) -> str:
    return " ".join(str(text).split())


@dataclass(frozen=True)
class ChmRow:
    attribute: str
    value: str
    labels: tuple[str, ...]
    path: tuple[str, ...]
    marked: bool


@dataclass(frozen=True)
class ChmSheet:
    file_name: str
    sha256: str
    rows: tuple[ChmRow, ...]


@dataclass(frozen=True)
class Entry:
    """One AOAV value's reference: concept `targets` (interim IDs), a `literal`, or `no_reference`."""

    field: str
    key: str
    origin: str
    targets: tuple[str, ...] = ()
    literal: str | None = None
    no_reference: bool = False


@dataclass
class Crosswalk:
    entries: dict[tuple[str, str], Entry] = field(default_factory=dict)
    fallbacks_applied: list[str] = field(default_factory=list)

    def lookup(self, field_name: str, value: object) -> Entry | None:
        """The entry for an AOAV value: by the value, else by `match` `null` or `filled`."""
        if value is None or collapse(value) == "":
            return self.entries.get((field_name, MATCH_NULL))
        return self.entries.get((field_name, collapse(value))) or self.entries.get((field_name, MATCH_FILLED))


def _filled(value: object) -> bool:
    return value is not None and str(value).strip() != ""


def _columns(header: Sequence[object], layout: Mapping[str, Any], sheet: str) -> tuple[int, list[int]]:
    names = [collapse(cell) if _filled(cell) else None for cell in header]
    wanted = [layout["values_column"], *layout["level_columns"]]
    missing = [name for name in wanted if name not in names]
    if missing:
        raise ValueError(f"sheet {sheet!r}: no column {', '.join(map(repr, missing))} in the header row")
    return names.index(layout["values_column"]), [names.index(name) for name in layout["level_columns"]]


def _cell(cells: Sequence[object], index: int) -> object:
    return cells[index] if index < len(cells) else None


def _chm_row(cells: Sequence[object], attribute: str, values: int, levels: Sequence[int], marked: str) -> ChmRow:
    label, first = _cell(cells, values + 1), _cell(cells, levels[0])
    labels = tuple(collapse(part) for part in str(label).split(",") if part.strip()) if _filled(label) else ()
    path = tuple(collapse(_cell(cells, i)) for i in levels if _filled(_cell(cells, i)))
    is_marked = _filled(first) and str(first).strip().startswith(marked)
    return ChmRow(attribute, collapse(_cell(cells, values)), labels, path, is_marked)


def read_chm_sheet(path: Path, layout: Mapping[str, Any]) -> ChmSheet:
    """CHM's crosswalk rows with a value, each with the attribute above it; the layout from the concepts file."""
    data = path.read_bytes()
    book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        if layout["sheet"] not in book.sheetnames:
            raise ValueError(f"{path.name} has no sheet {layout['sheet']!r}; it has {book.sheetnames}")
        rows = list(book[layout["sheet"]].iter_rows(values_only=True))
    finally:
        book.close()
    start, first = _header(rows, layout)
    values, levels = _columns(rows[start], layout, layout["sheet"])
    attribute, found = "", []
    for cells in rows[start + 1 :]:
        named = _cell(cells, first)
        attribute = collapse(named) if _filled(named) else attribute
        if _filled(_cell(cells, values)):
            found.append(_chm_row(cells, attribute, values, levels, layout["marked_prefix"]))
    return ChmSheet(path.name, hashlib.sha256(data).hexdigest(), tuple(found))


def _header(rows: Sequence[Sequence[object]], layout: Mapping[str, Any]) -> tuple[int, int]:
    """The header row's index and the column of its first filled cell, which must be the marker; the attribute names
    stand in that column. Columns before it may be empty, as in CHM's sheet."""
    for index, cells in enumerate(rows):
        first = next((column for column, cell in enumerate(cells) if _filled(cell)), None)
        if first is not None and collapse(cells[first]) == layout["header_starts_with"]:
            return index, first
    raise ValueError(f"sheet {layout['sheet']!r}: no row starts with {layout['header_starts_with']!r}")


def _resolved_fallbacks(owner_file: Mapping[str, Any], nodes: Mapping[str, Node]) -> tuple[dict, list[Problem]]:
    """CHM label -> interim ID, or None for `no_reference`."""
    found, problems = {}, []
    for entry in (owner_file.get("target_fallbacks") or {}).get("entries", []):
        target, problem = _owner_target(entry["target"], nodes, f"fallback for {entry['chm_target']!r}")
        problems += problem
        found[collapse(entry["chm_target"])] = target.targets[0] if target and target.targets else None
    return found, problems


def _owner_target(target: object, nodes: Mapping[str, Node], subject: str) -> tuple[Entry | None, list[Problem]]:
    """A node target as an entry template; a missing or relabelled node is a problem."""
    if target == NO_REFERENCE:
        return Entry("", "", OWNER, no_reference=True), []
    if isinstance(target, str):
        return Entry("", "", OWNER, literal=target), []
    node = by_stable_id(nodes).get(target["stable_id"])
    if node is None:
        return None, [Problem("stable_id_missing", target["stable_id"], f"{subject}; expected {target['label']!r}")]
    if node.label != target["label"]:
        detail = f"{subject}: {target['label']!r} is now {node.label!r}"
        return None, [Problem("label_changed", target["stable_id"], detail)]
    return Entry("", "", OWNER, targets=(node.interim_id,)), []


def _chm_targets(
    row: ChmRow, mode: str, nodes: Mapping[str, Node], scope: Sequence[Node], fallbacks: Mapping[str, str | None]
) -> tuple[list[str], list[str], list[Problem]]:
    """The row's interim IDs, the fallbacks applied, and the targets that resolve to nothing."""
    resolved, applied, problems = [], [], []
    wanted = [row.path] if mode == PATH else list(row.labels)
    for target in wanted:
        if mode == PATH:
            match = [n for n in nodes.values() if tuple(collapse(p) for p in n.path) == target]
        else:
            match = [n for n in scope if n.label == target]
        if len(match) == 1:
            resolved.append(match[0].interim_id)
        elif mode == LABEL and target in fallbacks:
            applied.append(f"{row.attribute} {row.value!r}: {target!r} -> {fallbacks[target] or NO_REFERENCE}")
            resolved += [fallbacks[target]] if fallbacks[target] else []
        else:
            shown = " / ".join(target) if mode == PATH else target
            detail = f"target {shown!r} matches {len(match)} nodes"
            problems.append(Problem("unresolved", f"{row.attribute} {row.value!r}", detail))
    return resolved, applied, problems


def chm_entries(
    sheet: ChmSheet,
    layout: Mapping[str, Any],
    nodes: Mapping[str, Node],
    scopes: Mapping[str, Sequence[Node]],
    owner_file: Mapping[str, Any],
) -> tuple[list[Entry], list[str], list[Problem]]:
    """CHM's entries for the attributes the layout names; gaps leave none. `scopes`: AOAV attribute -> its list."""
    fallbacks, problems = _resolved_fallbacks(owner_file, nodes)
    entries, applied = [], []
    for row in sheet.rows:
        mode = layout["fields"].get(row.attribute)
        if mode is None or row.marked or not (row.path if mode == PATH else row.labels):
            continue
        resolved, used, found = _chm_targets(row, mode, nodes, scopes.get(row.attribute, ()), fallbacks)
        applied, problems = applied + used, problems + found
        if not found:
            targets = tuple(dict.fromkeys(resolved))
            entries.append(Entry(row.attribute, row.value, CHM, targets=targets, no_reference=not targets))
    return entries, applied, problems


@dataclass(frozen=True)
class FallbackUse:
    """One owner fallback: `target` its stable ID or `no_reference`; `named` the CHM rows naming its label, `applied`
    those where it applied because the label does not resolve to exactly one node of the field's list."""

    chm_target: str
    target: str
    named: int
    applied: int


def fallback_uses(
    sheet: ChmSheet, layout: Mapping[str, Any], scopes: Mapping[str, Sequence[Node]], owner_file: Mapping[str, Any]
) -> list[FallbackUse]:
    """Every fallback of the owner's file, applied or not, in the file's order."""
    uses = []
    for entry in (owner_file.get("target_fallbacks") or {}).get("entries", []):
        label, target = collapse(entry["chm_target"]), entry["target"]
        rows = [r for r in sheet.rows if layout["fields"].get(r.attribute) == LABEL and not r.marked]
        naming = [r for r in rows if label in r.labels]
        applied = [r for r in naming if sum(1 for n in scopes.get(r.attribute, ()) if n.label == label) != 1]
        shown = target if isinstance(target, str) else target["stable_id"]
        uses.append(FallbackUse(label, shown, len(naming), len(applied)))
    return uses


def _owner_entry(
    name: str, raw: Mapping[str, Any], nodes: Mapping[str, Node], provinces: tuple[str, set[str]] | None
) -> tuple[Entry | None, list[Problem]]:
    key = collapse(raw["value"]) if "value" in raw else MATCHES[raw["match"]]
    template, problems = _owner_target(raw["target"], nodes, f"{name} {key!r}")
    if template is None:
        return None, problems
    if provinces and name == provinces[0] and template.literal and template.literal not in provinces[1]:
        problems.append(Problem("province_unknown", f"{name} {key!r}", f"{template.literal!r} is no ADM1 ID"))
    origin = raw.get("origin", OWNER)
    return Entry(name, key, origin, template.targets, template.literal, template.no_reference), problems


def owner_entries(
    owner_file: Mapping[str, Any], nodes: Mapping[str, Node], provinces: tuple[str, set[str]] | None
) -> tuple[list[Entry], list[Problem]]:
    """The owner's entries; `provinces` (the province field, the ADM1 IDs) checks the literal province IDs."""
    entries, problems = [], []
    for name, spec in owner_file["fields"].items():
        for entry, found in (_owner_entry(name, raw, nodes, provinces) for raw in spec["entries"]):
            problems += found
            entries += [entry] if entry else []
    return entries, problems


def merge(chm: Sequence[Entry], owner: Sequence[Entry]) -> tuple[Crosswalk, list[Problem]]:
    """One crosswalk; a value in both files, or repeated with other targets, is a problem."""
    crosswalk, problems = Crosswalk(), []
    for entry in (*chm, *owner):
        key = (entry.field, entry.key)
        earlier = crosswalk.entries.get(key)
        if earlier is None:
            crosswalk.entries[key] = entry
        elif earlier.origin != entry.origin:
            detail = "CHM's sheet and the owner's file map it"
            problems.append(Problem("in_both_files", f"{entry.field} {entry.key!r}", detail))
        elif earlier != entry:
            detail = f"mapped twice in the {entry.origin} file"
            problems.append(Problem("repeated", f"{entry.field} {entry.key!r}", detail))
    return crosswalk, problems


def is_compound(field_name: str, value: object, rules: Mapping[str, Any]) -> bool:
    compound = rules["compound"]
    return field_name == compound["field"] and value is not None and compound["separator"] in str(value)


def uncovered(crosswalk: Crosswalk, records: Sequence[Record], rules: Mapping[str, Any]) -> dict[str, Counter]:
    """Per reference field, the AOAV values neither file covers, with their record counts; compound values aside."""
    result: dict[str, Counter] = {}
    for field_name in rules["reference"].values():
        values = (r.reference.get(field_name) for r in records)
        missing = Counter(
            "null" if v is None else collapse(v)
            for v in values
            if not is_compound(field_name, v, rules) and crosswalk.lookup(field_name, v) is None
        )
        if missing:
            result[field_name] = missing
    return result


def uncovered_problems(found: Mapping[str, Counter]) -> list[Problem]:
    return [
        Problem("uncovered", f"{name} {value!r}", f"{count} record(s); in neither file")
        for name, values in found.items()
        for value, count in sorted(values.items())
    ]


@dataclass(frozen=True)
class CompoundComparison:
    values: int
    records: int
    only_corpus: tuple[str, ...]
    only_chm: tuple[str, ...]


def compare_compound(records: Sequence[Record], sheet: ChmSheet, rules: Mapping[str, Any]) -> CompoundComparison:
    """The corpus's compound values against CHM's marked rows of the same attribute."""
    name = rules["compound"]["field"]
    found = Counter(collapse(r.reference[name]) for r in records if is_compound(name, r.reference.get(name), rules))
    marked = {row.value for row in sheet.rows if row.attribute == name and row.marked}
    return CompoundComparison(
        len(found), sum(found.values()), tuple(sorted(found.keys() - marked)), tuple(sorted(marked - found.keys()))
    )

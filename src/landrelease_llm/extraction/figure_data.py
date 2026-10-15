# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The numbers and labels of a run's figures (P5b, Gate 1 package B2, owner, 2026-10-15): pure functions over
`metrics.json`, the manifest and `extraction.csv`, drawn by `figures.py`.

- **Labels arrive at runtime only:** f3's from the shown values of `weapon_type_confusion` (`"<stable ID> <label>"`),
  f2's uxo block from `reference.reports.uxo_block`, f5's rows from the rules' `evaluation.suicide_attack.values`.
  The names here ("Weapon type") are display text for the fields, not ontology labels.
- **A missing field, stratum or key** leaves its bar, panel or sentence out and is logged; nothing is invented.
- Counts, shares and labels only: no description, no evidence.
"""

import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from landrelease_llm.extraction.metrics import BUCKETS

logger = logging.getLogger("landrelease_llm.extraction.figures")

FIELDS, CHM_ENTRIES = "fields", "chm_entries"
OUTCOME_ROWS = (  # f1: display name, where in the stratum, the field
    ("Weapon type", FIELDS, "weapon_type"),
    ("Activation (IEDs)", FIELDS, "activation"),
    ("Target", FIELDS, "target"),
    ("Target, CHM mapping only", CHM_ENTRIES, "target"),
    ("Perpetrator", FIELDS, "perpetrator"),
    ("Perpetrator, CHM mapping only", CHM_ENTRIES, "perpetrator"),
    ("Legacy ordnance", FIELDS, "legacy_ordnance"),
    ("Province", FIELDS, "province"),
    ("Killed (total)", FIELDS, "killed_total"),
    ("Injured (total)", FIELDS, "injured_total"),
)
CONFIDENCE_FIELDS = (  # f2
    ("Weapon type", "weapon_type"),
    ("Target", "target"),
    ("Perpetrator", "perpetrator"),
    ("Legacy ordnance", "legacy_ordnance"),
    ("Province", "province"),
    ("Killed (total)", "killed_total"),
)
LEVELS = ("high", "medium", "low")
MIN_LEVEL_N = 10  # a confidence level with fewer records is left out
UNRESOLVED, NO_ANSWER = "unresolved", "no answer"
SAMPLE = "sample"
SUICIDE_COUNT = "killed_total"  # f5
LEGACY = "legacy_ordnance"


@dataclass(frozen=True)
class Outcome:
    """One f1 bar: the records with a reference, and how many of them are correct, more general, wrong or unanswered."""

    name: str
    n: int
    correct: int
    more_general: int
    wrong: int
    no_answer: int

    def counts(self) -> tuple[int, int, int, int]:
        return self.correct, self.more_general, self.wrong, self.no_answer


@dataclass(frozen=True)
class Level:
    """One f2 bar: a field's records at one confidence level and the correct among them."""

    level: str
    n: int
    correct: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.n


@dataclass(frozen=True)
class Matrix:
    """f3: reference rows against model columns, the last column "no answer"."""

    rows: tuple[str, ...]
    columns: tuple[str, ...]
    counts: tuple[tuple[int, ...], ...]

    def row_n(self, index: int) -> int:
        return sum(self.counts[index])

    @property
    def n(self) -> int:
        return sum(map(sum, self.counts))


@dataclass(frozen=True)
class Delivered:
    """f0: the records by event class and by the level of the place found, over every row of `extraction.csv`."""

    n: int
    event_class: Mapping[str, int]
    area_level: Mapping[str, int]


def figure_strata(metrics: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(stratum, file suffix): a sample's strata each with `_<name>`; otherwise the stratum its selection names."""
    selection, strata = metrics["selection"], metrics["strata"]
    if selection == SAMPLE:
        return [(name, f"_{name}") for name in strata]
    if selection not in strata:
        logger.warning("metrics.json has no stratum %r: no figure but f0", selection)
        return []
    return [(selection, "")]


def scope(stratum: str, n: int) -> str:
    """The records a figure covers, for its title."""
    return f"all {n:,} records" if stratum == "all" else f"stratum {stratum}, {n:,} records"


def footer(metrics: Mapping[str, Any], n: int, *lines: str) -> str:
    """Every footer: the run, the source line and `n`, then the figure's own lines."""
    return "\n".join((f"Run {metrics['run_id']} | {metrics['source']} | n = {n:,}", *lines))


def outcome(name: str, figures: Mapping[str, Any]) -> Outcome:
    """One field's outcome counts: f1's bar and the headline table's row both take them from here."""
    with_reference = figures["n"] - figures["no_reference"]["count"]
    return Outcome(
        name,
        with_reference,
        figures["correct"]["count"],
        figures["more_general"]["count"],
        figures["wrong"]["count"],
        with_reference - figures["scored"],
    )


def outcomes(stratum: Mapping[str, Any]) -> list[Outcome]:
    """f1's bars in order; a field missing from the stratum, or without a reference, is left out and logged."""
    found = []
    for name, where, field in OUTCOME_ROWS:
        figures = (stratum.get(where) or {}).get(field)
        if not figures or figures["n"] == figures["no_reference"]["count"]:
            logger.warning("no %s.%s with a reference: bar %r left out", where, field, name)
            continue
        found.append(outcome(name, figures))
    return found


def not_stated_at_zero(stratum: Mapping[str, Any], field: str) -> int:
    """The records whose reference is 0 and whose text gives no number, for f1's footer."""
    figures = stratum["fields"].get(field) or {}
    return ((figures.get("null") or {}).get("reference_0") or {}).get("not_stated", 0)


def confidence(stratum: Mapping[str, Any]) -> list[tuple[str, list[Level | None]]]:
    """f2: per field its three levels in order, None for a level missing or with fewer than `MIN_LEVEL_N` records."""
    found = []
    for name, field in CONFIDENCE_FIELDS:
        levels = ((stratum["fields"].get(field) or {}).get("by_confidence")) or {}
        if not levels:
            logger.warning("no fields.%s.by_confidence: %r left out", field, name)
            continue
        bars = [Level(key, levels[key]["n"], levels[key]["correct"]) if key in levels else None for key in LEVELS]
        found.append((name, [bar if bar and bar.n >= MIN_LEVEL_N else None for bar in bars]))
    return found


def uxo_sentence(metrics: Mapping[str, Any], stratum: Mapping[str, Any]) -> str | None:
    """f2's footer sentence on the uxo block's weak legacy reference; None, logged, without `reference.reports`."""
    shown = ((metrics["reference"].get("reports") or {}).get("uxo_block")) or None
    if shown is None:
        logger.warning("metrics.json has no reference.reports.uxo_block (evaluated before B2): f2's uxo note left out")
        return None
    stable_id, _, label = shown.partition(" ")
    table = stratum.get("legacy_ordnance_by_weapon_type", {}).get(stable_id, {})
    yes, no = sum(table.get("yes", {}).values()), sum(table.get("no", {}).values())
    field = metrics["reference"]["fields"][LEGACY]
    return (
        f"legacy ordnance: the reference's '{field}' is set for only {yes} of {yes + no} records whose reference "
        f"weapon type is {label or stable_id}, so its reference is weak"
    )


def _id_key(stable_id: str) -> tuple[str | int, ...]:
    """Stable IDs in their numeric order: `X-2` before `X-10`."""
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", stable_id))


def _parts(shown: str) -> list[tuple[str, str]]:
    """A shown value, one or several `"<stable ID> <label>"` joined by `, `, as (stable ID, label) pairs."""
    return [(head, label) for head, _, label in (part.partition(" ") for part in shown.split(", "))]


def _order(shown: str) -> tuple[tuple[str | int, ...], ...]:
    return tuple(_id_key(stable_id) for stable_id, _ in _parts(shown))


def label_of(shown: str) -> str:
    """The labels of a shown value; "no answer" for `unresolved`."""
    if shown == UNRESOLVED:
        return NO_ANSWER
    return ", ".join(label or stable_id for stable_id, label in _parts(shown))


def weapon_matrix(stratum: Mapping[str, Any]) -> Matrix:
    """f3: both blocks of `weapon_type_confusion` merged; rows and columns by stable ID, "no answer" always last."""
    cells: Counter[tuple[str, str]] = Counter()
    for block in stratum["weapon_type_confusion"].values():
        cells.update({(entry["reference"], entry["model"]): entry["count"] for entry in block})
    rows = tuple(sorted({row for row, _ in cells}, key=_order))
    answered = sorted({column for _, column in cells if column != UNRESOLVED}, key=_order)
    columns = (*answered, UNRESOLVED)
    return Matrix(rows, columns, tuple(tuple(cells[(row, column)] for column in columns) for row in rows))


def compound_excluded(stratum: Mapping[str, Any]) -> int:
    return stratum["fields"]["weapon_type"]["no_reference"]["by_reason"].get("compound", 0)


def suicide_rows(stratum: Mapping[str, Any], names: Mapping[str, str]) -> list[tuple[str, tuple[int, ...]]] | None:
    """f5: per reference value its buckets in order; the named values first as named, then the others as written.
    None, logged, without `casualties_by_suicide_attack` (evaluated before B1)."""
    split = (stratum.get("casualties_by_suicide_attack") or {}).get(SUICIDE_COUNT)
    if split is None:
        logger.warning("metrics.json has no casualties_by_suicide_attack (evaluated before B1): f5 left out")
        return None
    values = [value for value in names if value in split] + sorted(value for value in split if value not in names)
    rows = [(names.get(value, value), tuple(split[value].get(bucket, 0) for bucket in BUCKETS)) for value in values]
    return [(name, counts) for name, counts in rows if sum(counts)]


def delivered(rows: Sequence[Mapping[str, str]]) -> Delivered:
    """f0 from `extraction.csv`'s rows: an empty cell is no class, or no place."""
    return Delivered(
        len(rows),
        Counter(row["event_class"] for row in rows),
        Counter(row["area_level"] for row in rows),
    )


HEADLINE_COLUMNS = (
    "Field",
    "Scored",
    "Correct",
    "More general (at root)",
    "Wrong",
    "Accuracy",
    "Unresolved (by reason)",
    "No reference (by reason)",
)
HEADLINE_CHM = ("target", "perpetrator")  # the CHM-only rows, each after its field's row
HIERARCHY = ("weapon_type", "activation", "target", "perpetrator")  # the fields that can be more general
NONE_SHOWN = "—"


def _with_reasons(entry: Mapping[str, Any]) -> str:
    reasons = ", ".join(f"{reason} {count:,}" for reason, count in (entry.get("by_reason") or {}).items())
    return f"{entry['count']:,}: {reasons}" if reasons else f"{entry['count']:,}"


def _more_general(field: str, counts: Outcome, figures: Mapping[str, Any]) -> str:
    """The count and, in brackets, those that are a root of the field's list; "—" for a field without a hierarchy."""
    if field not in HIERARCHY:
        return NONE_SHOWN
    return f"{counts.more_general:,} ({figures['more_general_at_top']:,})"


def four_places(value: float | None) -> str:
    """A stored share as written, padded to four decimals (1.0 as 1.0000); never rounded again."""
    if value is None:
        return NONE_SHOWN
    whole, _, decimals = str(value).partition(".")
    return f"{whole}.{decimals.ljust(4, '0')}"


def _headline_row(field: str, name: str, figures: Mapping[str, Any], no_reference: str | None) -> dict[str, str]:
    """One row; correct, more general and wrong from `outcome`, the accuracy as `metrics.json` holds it."""
    counts = outcome(name, figures)
    cells = (
        name,
        f"{figures['scored']:,}",
        f"{counts.correct:,}",
        _more_general(field, counts, figures),
        f"{counts.wrong:,}",
        four_places(figures["accuracy"]),
        _with_reasons(figures["unresolved"]),
        no_reference if no_reference is not None else _with_reasons(figures["no_reference"]),
    )
    return dict(zip(HEADLINE_COLUMNS, cells, strict=True))


def headline_rows(stratum: Mapping[str, Any]) -> list[dict[str, str]]:
    """The Gate 1 table: every field of the stratum in order, the CHM-only rows after target and perpetrator.
    A key the table needs that is missing raises `KeyError` (a `metrics.json` from an older evaluate)."""
    rows = []
    for field, figures in stratum["fields"].items():
        rows.append(_headline_row(field, field.replace("_", " "), figures, None))
        if field in HEADLINE_CHM:
            chm = stratum["chm_entries"][field]
            rows.append(_headline_row(field, f"{field}, CHM only", chm, NONE_SHOWN))
    return rows

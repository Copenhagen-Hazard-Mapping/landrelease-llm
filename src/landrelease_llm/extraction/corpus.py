# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The incident records and the sample (P5b, owner, 2026-10-13).

The corpus is a GeoJSON file of points; the rules file names its ID field, its text field and its reference fields.
A record keeps the text the model reads (`description`) apart from the reference answers (`reference`) and the point.
A missing or repeated ID refuses the whole file before anything runs, and so does an ID a spreadsheet would read as a
formula (M-28: it is the first column of `extraction.csv`, written unescaped because code reads it back), and so does
an ID holding a control character (M-29: ESC, BEL or a C1 code would reach the terminal through the log); the refusal
gives counts, never a record.

The sample: every record of the mine stratum (any of the rules file's conditions on a reference field), and a random
stratum of `size` minus the mine stratum, at least `random_min`, drawn from the other records by a seeded generator.
Selecting the strata reads those reference fields; nothing of them reaches the model. The same seed and corpus give
the same IDs.
"""

import json
import logging
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from landrelease_llm import limits
from landrelease_llm.extraction.problems import Problem, refuse_if_any

logger = logging.getLogger("landrelease_llm.extraction.corpus")

# M-28 (Phase 10d): a leading =, +, @, tab or carriage return, or - unless the rest is digits, starts a formula.
FORMULA_START = ("=", "+", "@", "\t", "\r")
NEGATIVE_WHOLE = re.compile(r"-[0-9]+")
#: M-29 (Phase 10e): the Unicode category of a control character, U+0000-001F and U+007F-009F.
CONTROL = "Cc"


@dataclass(frozen=True)
class Record:
    """`point` is (longitude, latitude), None without a Point geometry; `reference` holds the reference fields only."""

    event_id: str
    description: str
    reference: Mapping[str, object]
    point: tuple[float, float] | None


@dataclass(frozen=True)
class Sample:
    seed: int
    mine: tuple[str, ...]
    random: tuple[str, ...]

    @property
    def ids(self) -> tuple[str, ...]:
        return self.mine + self.random


def _identifier(value: object) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _point(geometry: Mapping[str, Any] | None) -> tuple[float, float] | None:
    if not geometry or geometry.get("type") != "Point":
        return None
    longitude, latitude = geometry["coordinates"][:2]
    return float(longitude), float(latitude)


def formula_like(identifier: str) -> bool:
    """An ID a spreadsheet would read as a formula; a negative whole number is not one."""
    if identifier.startswith(FORMULA_START):
        return True
    return identifier.startswith("-") and NEGATIVE_WHOLE.fullmatch(identifier) is None


def has_control(identifier: str) -> bool:
    """An ID holding a control character; every other character, of any script, is left to the log's escaping."""
    return any(unicodedata.category(char) == CONTROL for char in identifier)


def id_problems(ids: Sequence[str | None], field: str) -> list[Problem]:
    """A missing, formula-like, control-holding or repeated record ID, as counts."""
    missing = sum(1 for i in ids if i is None)
    unsafe = sum(1 for i in ids if i is not None and formula_like(i))
    control = sum(1 for i in ids if i is not None and has_control(i))
    repeated = sum(1 for count in Counter(i for i in ids if i is not None).values() if count > 1)
    problems = [Problem("id_missing", field, f"{missing} record(s) without one")] if missing else []
    if unsafe:
        problems.append(Problem("id_unsafe", field, f"{unsafe} record(s) whose ID a spreadsheet reads as a formula"))
    if control:
        problems.append(Problem("id_control", field, f"{control} record(s) whose ID holds a control character"))
    if repeated:
        problems.append(Problem("id_repeated", field, f"{repeated} value(s) used more than once"))
    return problems


def read_corpus(path: Path, rules: Mapping[str, Any]) -> list[Record]:
    """Every record of the corpus file; refused when an ID is missing, formula-like, holds a control character or is
    repeated."""
    corpus = rules["corpus"]
    limits.refuse_large(path, limits.GEOJSON_MAX_BYTES)
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    properties = [feature.get("properties") or {} for feature in features]
    ids = [_identifier(p.get(corpus["id_field"])) for p in properties]
    refuse_if_any(id_problems(ids, corpus["id_field"]))
    return [
        Record(
            event_id,
            str(p.get(corpus["text_field"]) or ""),
            {name: p.get(name) for name in corpus["reference_fields"]},
            _point(feature.get("geometry")),
        )
        for event_id, p, feature in zip(ids, properties, features, strict=True)
    ]


def _meets(record: Record, condition: Mapping[str, Any]) -> bool:
    value = record.reference.get(condition["field"])
    if "equals" in condition:
        return value == condition["equals"]
    return value not in (None, "")


def mine_stratum(records: Sequence[Record], rules: Mapping[str, Any]) -> list[str]:
    """The IDs of the records meeting any of the stratum's conditions, sorted."""
    conditions = rules["sample"]["mine_stratum"]
    return sorted(r.event_id for r in records if any(_meets(r, c) for c in conditions))


def draw_sample(records: Sequence[Record], rules: Mapping[str, Any]) -> Sample:
    """The mine stratum and the seeded random stratum; a stratum size other than the expected one is logged."""
    sample = rules["sample"]
    mine = mine_stratum(records, rules)
    if len(mine) != sample["expected_mine_stratum"]:
        logger.warning("mine stratum: %d records, expected %d", len(mine), sample["expected_mine_stratum"])
    chosen = set(mine)
    others = sorted(r.event_id for r in records if r.event_id not in chosen)
    size = min(len(others), max(sample["size"] - len(mine), sample["random_min"]))
    drawn = random.Random(sample["seed"]).sample(others, size)
    return Sample(sample["seed"], tuple(mine), tuple(sorted(drawn)))

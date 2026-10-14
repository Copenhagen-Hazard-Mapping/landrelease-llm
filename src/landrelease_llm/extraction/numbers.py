# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The numbers a piece of evidence gives (P5b, owner, 2026-10-13): the number check of the casualty counts.

The forms come from the rules file's `numbers`, keyed by language; this module holds none of them. Words are whole
words, case folded: digits with or without thousands commas; the number words; a tens word with a unit after it
(`twenty-one`, `forty five`); `<n> hundred`, with the joiner and a compound after it (`one hundred and twenty`);
`<n> dozen` and `half a dozen`. A qualifier before a number (`at least`, `some`, ...) changes nothing: the number
that follows is read.

**Vague forms are matched first** (`a few`, `dozens`, `some` without a number after it, ...), and the words they
cover are not read again, so the `a` of `a few` never counts as 1. Among the number forms the longest wins: `a
dozen` is 12, not 1 and 12. Ordinals and parts of words give no number. The reading says which numbers were found, in
order, and whether a vague form was; what follows from that is the checks' decision.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# A digit group with thousands commas, a plain digit run, or a word; a digit run joined to letters (`2nd`) is no number.
TOKEN = re.compile(r"\d{1,3}(?:,\d{3})+(?![\w,])|\d+(?!\w)|[^\W\d_]+")
Phrase = tuple[str, ...]


@dataclass(frozen=True)
class NumberRules:
    words: Mapping[Phrase, int]
    tens: Mapping[str, int]
    tens_units: Mapping[str, int]
    hundred: str
    hundred_joiner: str
    dozen: str
    half_dozen: Phrase
    qualifiers: frozenset[Phrase]
    vague: tuple[Phrase, ...]  # longest first

    @classmethod
    def from_rules(cls, rules: Mapping[str, Any]) -> "NumberRules":
        """The rules file's `numbers` entry for its `lang`; refused when the language has none."""
        lang = rules["lang"]
        if lang not in rules["numbers"]:
            raise ValueError(f"no number forms for language '{lang}'; add them to extraction/rules/extraction.json")
        entry = rules["numbers"][lang]
        words = {tuple(word.split()): value for word, value in entry["words"].items()}
        return cls(
            words=words,
            tens=dict(entry["tens"]),
            tens_units={unit: words[(unit,)] for unit in entry["tens_units"]},
            hundred=entry["hundred"],
            hundred_joiner=entry["hundred_joiner"],
            dozen=entry["dozen"],
            half_dozen=tuple(entry["half_dozen"].split()),
            qualifiers=frozenset(tuple(q.split()) for q in entry["qualifiers"]),
            vague=tuple(sorted((tuple(v.split()) for v in entry["vague"]), key=len, reverse=True)),
        )


@dataclass(frozen=True)
class NumberReading:
    numbers: tuple[int, ...]
    vague: bool


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.casefold())


def _at(words: Sequence[str], index: int) -> str | None:
    return words[index] if index < len(words) else None


def _simple(words: Sequence[str], index: int, rules: NumberRules) -> tuple[int, int] | None:
    """A number below 100 at `index`: digits, a number word (the longest phrase first), or a tens word with its unit."""
    word = words[index]
    if word[0].isdigit():
        return int(word.replace(",", "")), 1
    for phrase in sorted(rules.words, key=len, reverse=True):
        if tuple(words[index : index + len(phrase)]) == phrase:
            return rules.words[phrase], len(phrase)
    if word in rules.tens:
        unit = rules.tens_units.get(_at(words, index + 1) or "")
        return (rules.tens[word] + unit, 2) if unit else (rules.tens[word], 1)
    return None


def _hundreds(words: Sequence[str], index: int, base: int, rules: NumberRules) -> tuple[int, int]:
    """`<base> hundred`, `index` being the hundred word, with the joiner and a compound after it if one follows: the
    value and the words taken from `index` on."""
    after = index + 1
    joined = after + 1 if _at(words, after) == rules.hundred_joiner else after
    rest = _simple(words, joined, rules) if joined < len(words) else None
    if rest and 1 <= rest[0] <= 99:
        return base * 100 + rest[0], joined + rest[1] - index
    return base * 100, 1


def number_at(words: Sequence[str], index: int, rules: NumberRules) -> tuple[int, int] | None:
    """The longest number form starting at `index`: its value and how many words it takes."""
    if tuple(words[index : index + len(rules.half_dozen)]) == rules.half_dozen:
        return 6, len(rules.half_dozen)
    simple = _simple(words, index, rules)
    if simple is None:
        return None
    value, length = simple
    following = _at(words, index + length)
    if following == rules.hundred and 1 <= value <= 9:
        extra_value, extra = _hundreds(words, index + length, value, rules)
        return extra_value, length + extra
    if following == rules.dozen and value >= 1:
        return value * 12, length + 1
    return value, length


def _vague_covered(words: Sequence[str], rules: NumberRules) -> list[bool]:
    """Per word, whether a vague form covers it; a qualifier with a number after it is no vague form."""
    covered = [False] * len(words)
    for index in range(len(words)):
        phrase = next((v for v in rules.vague if tuple(words[index : index + len(v)]) == v), None)
        if phrase is None or covered[index]:
            continue
        end = index + len(phrase)
        if phrase in rules.qualifiers and end < len(words) and number_at(words, end, rules):
            continue
        covered[index:end] = [True] * len(phrase)
    return covered


def read_numbers(text: str, rules: NumberRules) -> NumberReading:
    """The numbers `text` gives, in order, and whether it holds a vague form."""
    words = tokens(text)
    covered = _vague_covered(words, rules)
    numbers, index = [], 0
    while index < len(words):
        found = None if covered[index] else number_at(words, index, rules)
        if found is None:
            index += 1
            continue
        numbers.append(found[0])
        index += found[1]
    return NumberReading(tuple(numbers), any(covered))

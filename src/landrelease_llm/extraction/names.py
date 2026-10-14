# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Place-name normalisation (P5b, owner, 2026-10-13): one fixed function for the name as written and for every
gazetteer name and alias, so that they match exactly or not at all.

The eight steps, in order: Unicode NFKD with every combining mark removed; case folded; apostrophes and their
look-alikes removed; hyphens and dashes to a space; every other punctuation to a space; white space collapsed and
trimmed; an article removed as the first word when another word follows; a trailing word (`province`, ...) removed as
the last word when another word precedes. The articles and trailing words come from the rules file by language.
No fuzzy match, no edit distance and no transliteration happen here or anywhere.
"""

import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

APOSTROPHES = frozenset("'’‘ʼʿʾ`")
DASHES = frozenset("-‐–—")


@dataclass(frozen=True)
class NameRules:
    articles: frozenset[str]
    trailing_words: frozenset[str]

    @classmethod
    def from_rules(cls, rules: Mapping[str, Any]) -> "NameRules":
        """The rules file's `names` entry for its `lang`; refused when the language has none."""
        lang, names = rules["lang"], rules["names"]
        if lang not in names:
            raise ValueError(f"no name rules for language '{lang}'; add it to extraction/rules/extraction.json")
        entry = names[lang]
        return cls(frozenset(entry["articles"]), frozenset(entry["trailing_words"]))


def _character(char: str) -> str:
    """Steps 3 to 5 for one character: removed, a space, or kept."""
    if char in APOSTROPHES:
        return ""
    if char in DASHES or unicodedata.category(char).startswith("P"):
        return " "
    return char


def normalise_name(text: str, rules: NameRules) -> str:
    """The name in its matching form; an empty string when nothing is left."""
    decomposed = unicodedata.normalize("NFKD", text)
    folded = "".join(char for char in decomposed if not unicodedata.combining(char)).casefold()
    words = "".join(_character(char) for char in folded).split()
    if len(words) > 1 and words[0] in rules.articles:
        words = words[1:]
    if len(words) > 1 and words[-1] in rules.trailing_words:
        words = words[:-1]
    return " ".join(words)

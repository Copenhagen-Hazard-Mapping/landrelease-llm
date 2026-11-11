# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Masking personal names in a report: candidates, the owner's reviewed list, and the masking.

The candidate finder uses Python's `re` only, on the report's regular patterns (owner, 2026-09-29): it
writes candidate names to the names file for the owner to review and never prints or logs a name — only
their count. It refuses to overwrite an existing names file (owner, 2026-09-30). The names file lives
outside both repositories (`MASK_NAMES_FILE`); one line per person, variants of that person separated by
` | `; blank lines and `#` comments are skipped.

The masking replaces exactly the reviewed names, as whole words, the longest first, with one stable token
per person — `[PERSON-1]`, `[PERSON-2]`, … numbered by first appearance in the text. It returns spans as
offsets and tokens only; no name is stored. A chunk's content is masked from its source span, so
`mask(source[start:end]) = content` holds by construction.
"""

import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from landrelease_llm.database import ConfigError
from landrelease_llm.private_rules import REPOSITORY, load_private

logger = logging.getLogger(__name__)

MASK_NAMES_FILE_KEY = "MASK_NAMES_FILE"
VARIANT_SEPARATOR = "|"
Span = tuple[int, int, str]


def names_file(env: Mapping[str, str]) -> Path:
    """The path of the reviewed names file, from `.env`; refused if the key is absent, or if the path lies inside the
    repository, as `PRIVATE_RULES_DIR` is (owner, 2026-11-11). The message names the key, never the path."""
    value = env.get(MASK_NAMES_FILE_KEY)
    if not value:
        raise ConfigError(f"{MASK_NAMES_FILE_KEY} is not set in .env; name the reviewed names file")
    path = Path(value).expanduser()
    if path.resolve().is_relative_to(REPOSITORY):
        raise ConfigError(f"{MASK_NAMES_FILE_KEY} lies inside the repository; the names file stays outside it")
    return path


def load_masking_rules() -> dict[str, Any]:
    """The masking rules, from the private rules folder (M-12): the document to search and the candidate patterns (no
    names)."""
    return load_private("masking.json")


def find_candidates(text: str, patterns: Sequence[str]) -> list[str]:
    """Group 1 of every match of every pattern, each name once, in order of first appearance."""
    found: dict[int, str] = {}
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            found.setdefault(match.start(1), match.group(1))
    names: list[str] = []
    for _, name in sorted(found.items()):
        if name not in names:
            names.append(name)
    return names


def write_candidates(path: Path, names: Sequence[str]) -> int:
    """Write `names` one per line to `path`, which must not exist yet; return how many."""
    if path.exists():
        raise FileExistsError(f"{path} exists — a reviewed list is never overwritten; move it aside to regenerate")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
    logger.info("%d candidate names written to %s", len(names), path)
    return len(names)


def load_names(path: Path) -> list[list[str]]:
    """The reviewed persons: each a list of name variants; a name already listed is not repeated."""
    persons: list[list[str]] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        variants = [v.strip() for v in line.split(VARIANT_SEPARATOR) if v.strip() and v.strip() not in seen]
        if variants:
            persons.append(variants)
            seen.update(variants)
    return persons


def _occurrences(text: str, persons: Sequence[Sequence[str]]) -> list[tuple[int, int, int]]:
    """(start, end, person index) of every whole-word occurrence, the longest variants taken first."""
    variants = sorted(((v, k) for k, person in enumerate(persons) for v in person), key=lambda vk: -len(vk[0]))
    taken: list[tuple[int, int, int]] = []
    for variant, person in variants:
        for m in re.finditer(rf"(?<!\w){re.escape(variant)}(?!\w)", text):
            if all(m.end() <= s or m.start() >= e for s, e, _ in taken):
                taken.append((m.start(), m.end(), person))
    return sorted(taken)


def mask(text: str, persons: Sequence[Sequence[str]]) -> tuple[str, list[Span]]:
    """`text` with every reviewed name replaced by its person's token, and the spans (start, end, token)."""
    tokens: dict[int, str] = {}
    spans: list[Span] = []
    for start, end, person in _occurrences(text, persons):
        token = tokens.setdefault(person, f"[PERSON-{len(tokens) + 1}]")
        spans.append((start, end, token))
    return masked_content(text, spans, 0, len(text)), spans


def masked_content(text: str, spans: Sequence[Span], start: int, end: int) -> str:
    """`text[start:end]` with every span that overlaps it replaced by its token, also at the edges."""
    pieces, position = [], start
    for span_start, span_end, token in spans:
        if span_end <= start or span_start >= end:
            continue
        pieces.append(text[position : max(span_start, start)])
        pieces.append(token)
        position = min(span_end, end)
    pieces.append(text[position:end])
    return "".join(pieces)

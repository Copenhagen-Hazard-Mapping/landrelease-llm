# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The prompt and what is read back from an answer (Q4, Q10, Q12, owner, 2026-10-08).

Two messages and nothing else: the instructions, then the numbered sources (`[1]` … `[k]`: document, heading path,
pages, the text with note markers removed so that `[n]` means only a source) and the question. The answer's language
and its fixed "not in the sources" sentence come from `rules/answer.json`, keyed by language code; a language without
an entry is refused. Read back: the cited numbers, the citations outside the set, the "not in the sources" state (the
fixed sentence alone) and the flags — a citation outside the set, no citation, cut by the token limit.

Pure functions: no database, no model call. Whether a statement is supported by the source it cites is the owner's
judgement (Q11, Q12), not checked here.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

from landrelease_llm.answer.llm import Message, Reply
from landrelease_llm.prose.markers import without_markers
from landrelease_llm.retrieval.grade import ChunkView, pages_label

PROMPT_VERSION = "2026-10-09.1"
INSTRUCTIONS = (
    "You answer questions about mine action from the numbered sources given with the question, and from nothing "
    "else; add nothing from your own knowledge.\n"
    "Cite the source of every statement with its number in square brackets, such as [2], or [1][3] for several. "
    "Cite only the numbers of the sources given.\n"
    "If the sources do not contain the answer, reply with exactly this sentence and nothing else:\n"
    "{not_in_sources}\n"
    "Write the answer in {language}."
)
NO_SOURCES = "(none found)"
NO_HEADING = "no heading"
# `[1]`, `[1, 3]`, `[1; 3]`, `[١، ٣]`: `\d` takes any decimal digit, `int` reads Arabic-Indic digits too.
CITATION = re.compile(r"\[\s*(\d+(?:\s*[,;،]\s*\d+)*)\s*\]")
CITATION_SEPARATOR = re.compile(r"\s*[,;،]\s*")
FLAG_OUTSIDE = "citation_outside_set"
FLAG_NO_CITATION = "no_citation"
FLAG_TRUNCATED = "truncated"


@dataclass(frozen=True)
class Source:
    """The chunk sent as `[n]`; `n` is also its rank in the retrieval sent (1 = best)."""

    n: int
    score: float
    view: ChunkView
    sensitivity: str
    notes: bool = False  # its document records note markers; only for showing them (`answer.display`)


@dataclass(frozen=True)
class Assessment:
    cited: tuple[int, ...]
    outside: tuple[int, ...]
    not_in_sources: bool
    flags: tuple[str, ...]


def load_answer_rules() -> dict[str, Any]:
    """`rules/answer.json`: the number of sources sent, what an external provider may get, the languages."""
    raw = resources.files("landrelease_llm.answer").joinpath("rules", "answer.json").read_text(encoding="utf-8")
    return json.loads(raw)


def language_rules(rules: Mapping[str, Any], lang: str) -> Mapping[str, str]:
    """The answer language's name and its "not in the sources" sentence; a language without an entry is refused."""
    languages = rules["languages"]
    if lang not in languages:
        known = ", ".join(f"'{code}'" for code in sorted(languages))
        raise ValueError(f"no answer rules for language '{lang}'; add it to answer/rules/answer.json (known: {known})")
    return languages[lang]


def _format_source(source: Source) -> str:
    view = source.view
    headings = " > ".join(view.heading_path) or NO_HEADING
    return f"[{source.n}] {view.title} | {headings} | {pages_label(view)}\n{without_markers(view.content)}"


def build_messages(question: str, lang: str, sources: Sequence[Source], rules: Mapping[str, Any]) -> list[Message]:
    """The instructions, then the numbered sources and the question."""
    entry = language_rules(rules, lang)
    system = INSTRUCTIONS.format(not_in_sources=entry["not_in_sources"], language=entry["name"])
    listed = "\n\n".join(_format_source(source) for source in sources) or NO_SOURCES
    return [Message("system", system), Message("user", f"Sources:\n\n{listed}\n\nQuestion: {question}")]


def cited_numbers(text: str) -> tuple[int, ...]:
    """Every source number cited, in order of first appearance."""
    found: dict[int, None] = {}
    for match in CITATION.finditer(text):
        for number in CITATION_SEPARATOR.split(match.group(1)):
            found[int(number)] = None
    return tuple(found)


def assess(reply: Reply, source_count: int, not_in_sources: str) -> Assessment:
    """The citations of an answer to `source_count` sources, its state and its flags."""
    cited = cited_numbers(reply.text)
    outside = tuple(n for n in cited if not 1 <= n <= source_count)
    state = reply.text.strip() == not_in_sources
    flags = []
    if outside:
        flags.append(FLAG_OUTSIDE)
    if not cited and not state:
        flags.append(FLAG_NO_CITATION)
    if reply.truncated:
        flags.append(FLAG_TRUNCATED)
    return Assessment(cited, outside, state, tuple(flags))

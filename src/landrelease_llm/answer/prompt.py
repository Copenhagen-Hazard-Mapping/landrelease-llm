# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The prompt and what is read back from an answer (Q4, Q10, Q12, owner, 2026-10-08).

Two messages and nothing else: the instructions, then the numbered sources (`[1]` … `[k]`: document, heading path,
pages, the text with note markers removed so that `[n]` means only a source, and symbol-font list marks as bullets)
and the question. The answer's language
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

PROMPT_VERSION = "2026-10-12.2"
INSTRUCTIONS = (
    "You answer questions about mine action from the numbered sources given with the question, and from nothing "
    "else; add nothing from your own knowledge.\n"
    "Cite the source of every statement with its number in square brackets, such as [2], or [1][3] for several. "
    "Cite only the numbers of the sources given.\n"
    "If the question asks for something the sources do not cover, answer the rest and say in one sentence which "
    "part they do not cover. Do not otherwise comment on what the sources do not say.\n"
    "If the sources do not contain the answer at all, reply with exactly this sentence and nothing else:\n"
    "{not_in_sources}\n"
    "Write the whole answer in {language}, translating the wording of the sources where it is in another language; "
    "write no words of another language, except that a defined term may be followed once by the source's own term "
    "in parentheses. Names stay as the source writes them: places and people, abbreviations and acronyms (such as "
    "IMAS, NMAA, SHA, CHA, EO), device designations (such as PMN, VS-50, Valmara 69) and document titles; masked "
    "names such as [PERSON-20] stay exactly as they are."
)
NO_SOURCES = "(none found)"
NO_HEADING = "no heading"
# `[1]`, `[1, 3]`, `[1; 3]`, `[١، ٣]`: `\d` takes any decimal digit, `int` reads Arabic-Indic digits too.
CITATION = re.compile(r"\[\s*(\d+(?:\s*[,;،]\s*\d+)*)\s*\]")
CITATION_SEPARATOR = re.compile(r"\s*[,;،]\s*")
FLAG_OUTSIDE = "citation_outside_set"
FLAG_NO_CITATION = "no_citation"
FLAG_TRUNCATED = "truncated"
# List marks of a symbol font that PDFs carry as private-use characters (owner, 2026-10-12): IMAS 07.11 holds U+F02D;
# a browser shows them as empty boxes. Shown and sent as a bullet; the stored text keeps them; others unchanged.
SYMBOL_MARKS = {"\uf02d": "•", "\uf0b7": "•"}
_SYMBOL_TABLE = str.maketrans(SYMBOL_MARKS)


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


def readable(text: str) -> str:
    """The text with the known symbol-font list marks as bullets (`SYMBOL_MARKS`)."""
    return text.translate(_SYMBOL_TABLE)


def _format_source(source: Source) -> str:
    view = source.view
    headings = " > ".join(view.heading_path) or NO_HEADING
    return f"[{source.n}] {view.title} | {headings} | {pages_label(view)}\n{without_markers(readable(view.content))}"


def build_messages(question: str, lang: str, sources: Sequence[Source], rules: Mapping[str, Any]) -> list[Message]:
    """The instructions, then the numbered sources and the question."""
    entry = language_rules(rules, lang)
    system = INSTRUCTIONS.format(not_in_sources=entry["not_in_sources"], language=entry["name"])
    listed = "\n\n".join(_format_source(source) for source in sources) or NO_SOURCES
    return [Message("system", system), Message("user", f"Sources:\n\n{listed}\n\nQuestion: {question}")]


def cited_numbers(text: str) -> tuple[int, ...]:
    """Every source number cited, in order of first appearance. A number `int()` cannot read (more than 4,300
    digits) is no source number and is skipped (M-18); an answer citing only such numbers is flagged as without
    citation."""
    found: dict[int, None] = {}
    for match in CITATION.finditer(text):
        for number in CITATION_SEPARATOR.split(match.group(1)):
            try:
                found[int(number)] = None
            except ValueError:
                continue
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

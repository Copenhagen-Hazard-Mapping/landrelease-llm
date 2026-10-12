# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""How an answer and its sources are shown — the same in the terminal (`answer.terminal`) and the interface (`ui`).

Q4 (owner, 2026-10-12): sources are `[n]`, as the answer cites them; a note marker in a source's text is shown as
`(note 38)`, only in a document with notes (its `attrs` record note markers, which only a document whose rule has
notes can have), found with the ingestion's own pattern (`prose.markers.MARKER`). Bracketed numbers in other
documents stay as they are; the stored text keeps ` [38]`. Symbol-font list marks show as `•`, as they are sent.
Pure functions: no database, no Streamlit.
"""

import re

from landrelease_llm.answer.answer import DENSE
from landrelease_llm.answer.llm import Reply
from landrelease_llm.answer.prompt import (
    FLAG_NO_CITATION,
    FLAG_OUTSIDE,
    FLAG_TRUNCATED,
    Assessment,
    Source,
    readable,
)
from landrelease_llm.answer.smoke import MISSING
from landrelease_llm.prose.markers import MARKER
from landrelease_llm.retrieval.ask import SNIPPET

FLAG_LABELS = {
    FLAG_OUTSIDE: "citation outside the set",
    FLAG_NO_CITATION: "no citation",
    FLAG_TRUNCATED: "cut by the token limit",
}
RETRIEVAL_LABELS = {
    DENSE: "dense only — the corpus holds no chunks in the question's language",
}
FUSED_LABEL = "RRF over BM25 and dense"
NO_FLAGS = "none"
NOTE = " (note {})"
_DIGITS = re.compile(r"\d+")


def _note(marker: re.Match[str]) -> str:
    return NOTE.format(_DIGITS.search(marker.group()).group())


def shown_text(source: Source) -> str:
    """The source's text as shown: symbol-font list marks as bullets (`prompt.SYMBOL_MARKS`), as sent to the model;
    note markers as `(note n)` in a document with notes."""
    content = readable(source.view.content)
    return MARKER.sub(_note, content) if source.notes else content


def excerpt(source: Source) -> str:
    """The first `SNIPPET` characters of the shown text, whitespace collapsed."""
    return " ".join(shown_text(source).split())[:SNIPPET]


def retrieval_label(method: str) -> str:
    return RETRIEVAL_LABELS.get(method, FUSED_LABEL)


def flags_label(assessment: Assessment) -> str:
    """The flags in words, the citations outside the set in parentheses; `none` without flags."""
    labels = []
    for flag in assessment.flags:
        label = FLAG_LABELS[flag]
        if flag == FLAG_OUTSIDE:
            label += " (" + ", ".join(str(n) for n in assessment.outside) + ")"
        labels.append(label)
    return "; ".join(labels) or NO_FLAGS


def _or_missing(value: int | None) -> str:
    return MISSING if value is None else str(value)


def tokens_label(reply: Reply) -> str:
    """The token counts, `missing` where the provider reported none."""
    return f"prompt {_or_missing(reply.prompt_tokens)}, completion {_or_missing(reply.completion_tokens)}"

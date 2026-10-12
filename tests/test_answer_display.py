# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""How an answer and its sources are shown, in the terminal and in the interface alike (Q4, owner, 2026-10-12).

Sources stay `[n]`, as the answer cites them; a note marker in an excerpt is shown as `(note 38)`, only in a document
with notes, with the ingestion's marker pattern. The stored text keeps ` [38]`. No database, no Streamlit.
"""

from landrelease_llm.answer import display
from landrelease_llm.answer.answer import Prepared, finish
from landrelease_llm.answer.llm import Message, Reply
from landrelease_llm.answer.prompt import Source
from landrelease_llm.retrieval.grade import ChunkView

TEXT = "Victims [38] include [PERSON-2] and survivors.[4] See [12, 13]."


def _source(content: str, notes: bool) -> Source:
    return Source(n=3, score=0.1, view=ChunkView(7, "T", (), 1, 1, content), sensitivity="public", notes=notes)


def test_a_note_marker_in_a_document_with_notes_is_shown_as_a_note() -> None:
    source = _source(TEXT, notes=True)
    assert display.shown_text(source) == "Victims (note 38) include [PERSON-2] and survivors.[4] See [12, 13]."
    assert source.view.content == TEXT


def test_bracketed_numbers_in_a_document_without_notes_stay_as_they_are() -> None:
    assert display.shown_text(_source(TEXT, notes=False)) == TEXT


def test_a_source_has_no_notes_unless_its_document_records_them() -> None:
    assert Source(n=1, score=0.1, view=ChunkView(7, "T", (), 1, 1, ""), sensitivity="public").notes is False


def test_the_excerpt_collapses_whitespace_shows_notes_and_keeps_two_hundred_characters() -> None:
    source = _source("Victims  [38]\n" + "x" * 300, notes=True)
    excerpt = display.excerpt(source)
    assert excerpt.startswith("Victims (note 38) xxx")
    assert len(excerpt) == display.SNIPPET == 200


def test_the_labels_name_the_retrieval_the_flags_the_state_and_the_tokens() -> None:
    prepared = Prepared("q", "en", "dense", (_source("t", False),), (Message("system", "s"),), "Not in the sources.")
    answered = finish(prepared, Reply("Cancel [1] [5]", "m", None, 4, "length"))
    assert display.retrieval_label(answered.prepared.method) == (
        "dense only — the corpus holds no chunks in the question's language"
    )
    assert display.retrieval_label("rrf") == "RRF over BM25 and dense"
    assert display.flags_label(answered.assessment) == "citation outside the set (5); cut by the token limit"
    assert display.tokens_label(answered.reply) == "prompt missing, completion 4"


def test_symbol_font_list_marks_are_shown_as_bullets_in_every_document() -> None:
    """Owner, 2026-10-12: the same table as the text sent (`prompt.SYMBOL_MARKS`); the stored text unchanged."""
    content = "Steps:\n\uf02d survey [3]\n\uf0b7 clearance\n\ue000"
    assert display.shown_text(_source(content, notes=False)) == "Steps:\n• survey [3]\n• clearance\n\ue000"
    assert display.shown_text(_source(content, notes=True)) == "Steps:\n• survey (note 3)\n• clearance\n\ue000"
    assert display.excerpt(_source(content, notes=False)).startswith("Steps: • survey")

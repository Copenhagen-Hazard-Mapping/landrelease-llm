# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Note markers (P3 follow-up, F4; owner, 2026-10-06): found by the note sequence, written ` [n]`, in the reading step,
only for documents whose rule has notes; left out of the BM25 text, the embedded text, the context and the heading path
(A5, Q5); kept in `content`. Synthetic documents only. Tests marked `db` use the test database at the head revision.
"""

from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from pdf_fixture import make_pdf
from test_prose_chunking import REPORT, _before, _doc

from landrelease_llm.prose.chunking import chunk_document
from landrelease_llm.prose.embedding import embed_missing
from landrelease_llm.prose.markers import load_marker_exceptions, mark_notes, read_source, without_markers
from landrelease_llm.prose.masking import mask
from landrelease_llm.prose.store import chunk_rows, document_row

NOTES = {**REPORT, "chapters": 2, "notes": {"first_pattern": r"^1\s+\S", "expected": 6}}
BODY = [
    ("1. SAMPLE MINEFIELDS", True, 12),
    ("KANDI1 MINEFIELD: Guns Removed",),
    ("Ref: 1",),
    ("Findings: the Kon2 minefield had dense concentrations.3 Some VS-50 mines and X1 markers.",),
    ("Report: of 1,652 patients, who 4 recommenced, PMN5 and 39776 involved; Karim7 left.",),
    ("2. RECOMMENDATIONS", True, 12),
    ("1 First note.",),
    ("2 Second.",),
    ("3 Third.",),
    ("4 Fourth.",),
    ("5 Fifth.",),
    ("6 Sixth.",),
]


def _marked(exceptions: list[dict] | None = None) -> tuple:
    return mark_notes(_doc(*BODY), NOTES, exceptions or [])


def words(text: str) -> int:
    return len(text.split())


def test_markers_glued_to_a_word_or_to_punctuation_become_a_reference_set_off_by_a_space() -> None:
    document, issues = _marked()

    assert "KANDI [1] MINEFIELD" in document.text
    assert "the Kon [2] minefield had dense concentrations. [3] Some" in document.text
    assert "PMN [5] and" in document.text
    assert document.note_markers == 4
    assert issues == []


def test_numbers_outside_the_note_sequence_are_left_as_they_are() -> None:
    """`X1` comes after marker 3, `1,652` exceeds the notes, `VS-50` follows a hyphen, `39776` a space, `Karim7`
    exceeds the six notes."""
    text = _marked()[0].text

    for kept in ("VS-50 mines and X1 markers", "of 1,652 patients", "who 4 recommenced", "39776 involved", "Karim7"):
        assert kept in text


def test_the_exceptions_add_and_refuse_markers_by_content_and_report_an_entry_that_matches_nothing() -> None:
    exceptions = [
        {"note": 4, "context": "who 4 recommenced", "action": "add"},
        {"note": 6, "context": "39776 involved", "action": "add"},
        {"note": 5, "context": "PMN5 and", "action": "refuse"},
        {"note": 9, "context": "nowhere in the text", "action": "add"},
    ]

    document, issues = _marked(exceptions)

    assert "who [4] recommenced, PMN5 and 3977 [6] involved" in document.text
    assert document.note_markers == 5
    assert issues == ["marker exception for note 9 ('nowhere in the text'): the context occurs 0 times; not applied"]


def test_an_added_marker_is_the_note_number_that_ends_its_digit_run() -> None:
    """A marker glued to a figure ends it: in `21777`, note 77 is the last two digits, not the first `77` found."""
    body = [*BODY[:4], ("Report: of these, 21777 involved surgery.",), *BODY[5:]]
    rule = {**NOTES, "notes": {**NOTES["notes"], "expected": 80}}
    exceptions = [{"note": 77, "context": "of these, 21777 involved", "action": "add"}]

    document, issues = mark_notes(_doc(*body), rule, exceptions)

    assert "of these, 217 [77] involved" in document.text and issues == []


@pytest.mark.parametrize("letter", ["It", "it"])
def test_a_marker_followed_directly_by_a_letter_gets_a_space_so_dropping_it_glues_no_words(letter: str) -> None:
    """F8 (owner, 2026-10-06): `guards.14It` would leave `guards.It` once ` [n]` is dropped — any letter."""
    body = [*BODY[:4], (f"Findings: the Kon2 minefield had guards.3{letter} was dense.",), *BODY[5:]]

    document, _ = mark_notes(_doc(*body), NOTES, [])

    assert f"had guards. [3] {letter} was dense." in document.text
    assert f"had guards. {letter} was dense." in without_markers(document.text)


def test_lines_and_pages_follow_the_inserted_markers_and_every_chunk_recovers_its_text() -> None:
    before = _doc(*BODY)
    document, _ = mark_notes(before, NOTES, [])

    assert [line.text(document.text) for line in document.lines][3] == (
        "Findings: the Kon [2] minefield had dense concentrations. [3] Some VS-50 mines and X1 markers."
    )
    assert len(document.lines) == len(before.lines)
    assert all(document.page_of(line.start) == line.page for line in document.lines)
    for chunk in chunk_document(document, NOTES, words, 400):
        assert chunk.content(document.text) == document.text[chunk.char_start : chunk.char_end]


def test_a_name_glued_to_a_marker_is_masked_as_a_whole_word() -> None:
    """A4: `Karim7` escaped whole-word masking; `Karim [7]` does not."""
    text = mark_notes(_doc(*BODY, ("7 Seventh.",)), {**NOTES, "notes": {**NOTES["notes"], "expected": 7}}, [])[0].text

    masked, spans = mask(text, [["Karim"]])

    assert "[PERSON-1] [7] left." in masked and len(spans) == 1


def test_a_notes_document_that_already_holds_a_bracketed_number_is_refused_naming_page_and_context() -> None:
    with pytest.raises(ValueError, match=r"page 1: .*sources \[7\] say"):
        mark_notes(_doc(*BODY[:3], ("Findings: two sources [7] say so.",), *BODY[5:]), NOTES, [])


def test_the_pattern_drops_exactly_the_space_and_the_marker_and_never_a_person_token() -> None:
    assert without_markers("the Kon [43] minefield; concentrations. [47] Some [PERSON-2] said") == (
        "the Kon minefield; concentrations. Some [PERSON-2] said"
    )


def test_in_a_notes_document_the_bm25_text_context_and_heading_path_lose_the_markers_but_content_keeps_them() -> None:
    document, _ = _marked()
    spans = mask(document.text, [["Karim"]])[1]
    rows = chunk_rows(document, chunk_document(document, NOTES, words, 400, spans), spans, "en", words)

    entry = next(row for row in rows if "Ref: 1" in row.content)
    assert "Kon [2] minefield" in entry.content
    assert "[2]" not in entry.content_norm and "Kon minefield" in entry.content_norm
    assert entry.heading_path[-1] == "KANDI MINEFIELD: Guns Removed"
    assert entry.context.splitlines()[0] == "KANDI MINEFIELD: Guns Removed"
    assert document_row(_META, document, spans, "pdfplumber x")["attrs"]["note_markers"] == 4


def test_a_document_without_notes_keeps_its_bracketed_numbers_everywhere() -> None:
    """The IMAS 07.11 case: 11 bracketed numbers that are not markers."""
    document = _doc(
        *_before(3),
        ("3. SURVEYED AREAS", True, 12),
        ("NORTH FIELD: Mines",),
        ("Ref: 1",),
        ("Findings: as in [3] and [4].",),
    )
    rows = chunk_rows(document, chunk_document(document, REPORT, words, 400), [], "en", words)

    entry = next(row for row in rows if "Ref: 1" in row.content)
    assert "as in [3] and [4]." in entry.content_norm
    assert "note_markers" not in document_row(_META, document, [], "pdfplumber x")["attrs"]


_META = {
    "file": "doc.pdf",
    "title": "A synthetic report",
    "doc_type": "vocab-document-type:report",
    "lang": "en",
    "sensitivity": "public",
    "source_org": "A publisher",
    "data_terms": "publisher's copyright",
}


def test_reading_marks_notes_only_for_a_rule_with_notes(tmp_path: Path) -> None:
    lines = [(*line, False, 10)[:3] for line in BODY]
    path = tmp_path / "doc.pdf"
    path.write_bytes(make_pdf([lines]))

    with_notes, _ = read_source(path, NOTES, (), [])
    without, _ = read_source(path, REPORT, (), [])

    assert "Kon [2] minefield" in with_notes.text and with_notes.note_markers == 4
    assert "Kon2 minefield" in without.text and without.note_markers == 0


def test_the_committed_marker_exceptions_name_a_note_a_context_and_an_action() -> None:
    """Empty until the owner's review (A1); each entry by content, never by position."""
    for entries in load_marker_exceptions().values():
        for entry in entries:
            assert set(entry) == {"note", "context", "action"} and entry["action"] in {"add", "refuse"}


@pytest.mark.db
def test_the_embedded_text_of_a_notes_document_loses_its_markers_and_another_keeps_its_brackets(
    empty_database_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "head")
    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        for sha, attrs in (("notes", '{"note_markers": 2}'), ("plain", "{}")):
            conn.execute(
                "INSERT INTO rag.document (sha256, source_uri, lang, parser, parser_version, attrs) "
                "VALUES (%s, %s, 'en', 'manual', '0', %s::jsonb)",
                [sha, f"test://{sha}", attrs],
            )
        conn.execute(
            "INSERT INTO rag.chunk (document_id, seq, lang, context, content, content_norm) VALUES "
            "(1, 1, 'en', 'KANDI MINEFIELD', 'the Kon [1] minefield; concentrations. [2] Some', 'x'), "
            "(2, 1, 'en', NULL, 'as in [3] and [4].', 'x')"
        )
    texts: list[str] = []

    with psycopg.connect(empty_database_url, connect_timeout=5) as conn:
        embed_missing(conn, 1, lambda batch: (texts.extend(batch), [[0.5] * 1024 for _ in batch])[1], 2)

    assert texts == ["KANDI MINEFIELD\n\nthe Kon minefield; concentrations. Some", "as in [3] and [4]."]

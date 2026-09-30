# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Chunking an extracted document: numbered clauses, glossary terms, report entries, the size limit.

Synthetic documents only, built here as reader output; a word counter stands in for the BGE-M3
tokenizer, so no model is loaded. No database.
"""

from landrelease_llm.prose.chunking import Chunk, chunk_document
from landrelease_llm.prose.reader import ExtractedDocument, TextLine

LIMIT = 12  # words, standing in for tokens


def words(text: str) -> int:
    return len(text.split())


def _doc(*lines: tuple) -> ExtractedDocument:
    """A document from (text, bold, size, page) lines; bold, size and page optional."""
    text, out, starts = "", [], {}
    for raw in lines:
        line_text, bold, size, page = (*raw, *(False, 10.0, 1)[len(raw) - 1 :])
        if out:
            text += "\n"
        starts.setdefault(page, len(text))
        out.append(TextLine(len(text), len(text) + len(line_text), page, bold, float(size)))
        text += line_text
    pages = max(starts)
    return ExtractedDocument("doc.pdf", "0" * 64, text, out, [starts[p] for p in range(1, pages + 1)], 0)


def _contents(document: ExtractedDocument, chunks: list[Chunk]) -> list[str]:
    return [chunk.content(document.text) for chunk in chunks]


NUMBERED = {"kind": "numbered", "clause_pattern": r"^(\d+(?:\.\d+)*)\.?\s+\S", "front_matter": "front matter"}
GLOSSARY = {"kind": "glossary", "headword_size": 10.0, "section": "Terms", "front_matter": "front matter"}
REPORT = {
    "kind": "report",
    "front_matter": "front matter",
    "chapter_pattern": r"^\d{1,2}\.\s+[A-Z][A-Z \-]+$",
    "section_pattern": r"^[A-Z]\.\s+.*Governorate$",
    "entry_marker": "Ref:",
    "field_labels": [
        "Area:",
        "Position:",
        "Location:",
        "Findings:",
        "Report:",
        "Technical Appraisal:",
        "Technical Assessment:",
        "Technical Assesment:",
    ],
    "context_field": "Area:",
}


def test_every_chunk_recovers_its_text_from_its_offsets_and_knows_its_pages() -> None:
    document = _doc(
        ("Foreword text here.", False, 10.0, 1), ("1 Scope", False, 10.0, 2), ("It applies.", False, 10.0, 2)
    )

    chunks = chunk_document(document, NUMBERED, words, LIMIT)

    assert _contents(document, chunks) == ["Foreword text here.", "1 Scope\nIt applies."]
    assert [(c.seq, c.page_from, c.page_to) for c in chunks] == [(1, 1, 1), (2, 2, 2)]
    assert all(c.token_count == words(c.content(document.text)) for c in chunks)


def test_numbered_clauses_are_one_chunk_each_with_the_chain_of_clauses_as_heading_path() -> None:
    document = _doc(
        ("3 Terms",),
        ("3.1 land release",),
        ("the process of release.",),
        ("5 Process",),
        ("5.2 Survey",),
        ("5.2.1 Non-technical survey is done.",),
    )

    chunks = chunk_document(document, NUMBERED, words, LIMIT)

    assert [(c.heading_path, c.content(document.text)) for c in chunks] == [
        (("3 Terms",), "3 Terms"),
        (("3 Terms", "3.1 land release"), "3.1 land release\nthe process of release."),
        (("5 Process",), "5 Process"),
        (("5 Process", "5.2 Survey"), "5.2 Survey"),
        (("5 Process", "5.2 Survey", "5.2.1 Non-technical survey is done."), "5.2.1 Non-technical survey is done."),
    ]


def test_a_unit_over_the_limit_is_split_at_sentences_and_every_piece_keeps_the_heading_path() -> None:
    sentences = "One two three four five six. Seven eight nine ten eleven twelve. Thirteen fourteen fifteen sixteen."
    document = _doc(("7 Long clause",), (sentences,))

    chunks = chunk_document(document, NUMBERED, words, LIMIT)

    assert _contents(document, chunks) == [
        "7 Long clause\nOne two three four five six.",
        "Seven eight nine ten eleven twelve. Thirteen fourteen fifteen sixteen.",
    ]
    assert all(c.token_count <= LIMIT and c.heading_path == ("7 Long clause",) for c in chunks)
    assert [c.seq for c in chunks] == [1, 2]


def test_a_sentence_over_the_limit_is_split_at_whitespace() -> None:
    document = _doc(("8 Run on",), (" ".join(f"w{n}" for n in range(30)),))

    chunks = chunk_document(document, NUMBERED, words, LIMIT)

    assert all(c.token_count <= LIMIT for c in chunks)
    assert " ".join(_contents(document, chunks)).split() == document.text.split()


def test_a_glossary_term_is_one_chunk_even_when_its_headword_wraps() -> None:
    document = _doc(
        ("IMAS 04.10 Glossary", False, 11.0),
        ("anti-personnel", True, 10.0),
        ("mine", True, 10.0),
        ("a mine designed to injure people.", False, 10.0),
        ("area reduction", True, 10.0),
        ("the process of reducing an area.", False, 10.0),
    )

    chunks = chunk_document(document, GLOSSARY, words, LIMIT)

    assert [(c.heading_path, c.content(document.text)) for c in chunks] == [
        (("front matter",), "IMAS 04.10 Glossary"),
        (("Terms", "anti-personnel mine"), "anti-personnel\nmine\na mine designed to injure people."),
        (("Terms", "area reduction"), "area reduction\nthe process of reducing an area."),
    ]


def _report() -> ExtractedDocument:
    return _doc(
        ("Introduction text.",),
        ("REMOVED",),
        ("A. PLACE Governorate",),
        ("NORTH FIELD near a village",),
        ("Ref: 1",),
        ("Area: hillside by the road",),
        ("Position: Lat: 36 12’34.5” N Long: 44 01’02.0” E",),
        ("Findings: mines seen.",),
        ("SOUTH FIELD by the river",),
        ("Ref: 2",),
        ("Area: river bank",),
        ("Location: south of the bridge one two three",),
        ("Report: four five six seven eight nine ten eleven twelve",),
        ("Technical Assesment: thirteen fourteen fifteen sixteen seventeen",),
    )


def test_a_report_entry_starts_at_the_line_before_its_marker_and_carries_its_header_as_context() -> None:
    document = _report()

    chunks = chunk_document(document, REPORT, words, 40)

    assert [(c.heading_path, c.content(document.text).splitlines()[0]) for c in chunks] == [
        (("front matter",), "Introduction text."),
        (("REMOVED",), "REMOVED"),
        (("REMOVED", "A. PLACE Governorate"), "A. PLACE Governorate"),
        (("REMOVED", "A. PLACE Governorate", "NORTH FIELD near a village"), "NORTH FIELD near a village"),
        (("REMOVED", "A. PLACE Governorate", "SOUTH FIELD by the river"), "SOUTH FIELD by the river"),
    ]
    assert chunks[3].context == "NORTH FIELD near a village\nA. PLACE Governorate\nArea: hillside by the road"
    assert chunks[0].context is None


def test_a_report_entry_over_the_limit_is_split_at_its_field_labels_only() -> None:
    document = _report()

    chunks = [
        c for c in chunk_document(document, REPORT, words, LIMIT) if c.heading_path[-1] == "SOUTH FIELD by the river"
    ]

    assert [c.content(document.text).splitlines()[0] for c in chunks] == [
        "SOUTH FIELD by the river",
        "Location: south of the bridge one two three",
        "Report: four five six seven eight nine ten eleven twelve",
        "Technical Assesment: thirteen fourteen fifteen sixteen seventeen",
    ]
    assert {c.context for c in chunks} == {"SOUTH FIELD by the river\nA. PLACE Governorate\nArea: river bank"}
    assert [c.seq for c in chunks] == sorted(c.seq for c in chunks)
    assert all(c.token_count <= LIMIT for c in chunks)


STANDARD = {**NUMBERED, "clause_pattern": r"^(\d+(?:\.\d+)*)\.?(?:\s+\S|$)", "top_level_min_size": 11.0}


def test_a_clause_number_alone_on_its_line_takes_the_next_line_as_its_heading() -> None:
    document = _doc(("3 Terms", False, 11.3), ("3.1",), ("land release",), ("the process of release.",))

    chunks = chunk_document(document, STANDARD, words, LIMIT)

    assert [(c.heading_path, c.content(document.text)) for c in chunks] == [
        (("3 Terms",), "3 Terms"),
        (("3 Terms", "3.1 land release"), "3.1\nland release\nthe process of release."),
    ]


def test_top_level_numbers_below_heading_size_are_not_clauses() -> None:
    document = _doc(
        ("Contents", False, 11.3),
        ("1 Scope 6", False, 9.3),
        ("1 Scope", False, 11.3),
        ("It applies here.", False, 9.3),
        ("7", False, 9.3),
        ("1.1 Detail follows.", False, 9.3),
    )

    chunks = chunk_document(document, STANDARD, words, LIMIT)

    assert [c.heading_path for c in chunks] == [("front matter",), ("1 Scope",), ("1 Scope", "1.1 Detail follows.")]
    assert chunks[1].content(document.text) == "1 Scope\nIt applies here.\n7"


def test_subclauses_before_the_first_top_level_clause_are_front_matter() -> None:
    document = _doc(
        ("Contents", False, 11.3),
        ("1 Scope 6", False, 9.3),
        ("1.1 Detail 6", False, 9.3),
        ("1 Scope", False, 11.3),
        ("1.1 Detail follows.", False, 9.3),
    )

    chunks = chunk_document(document, STANDARD, words, LIMIT)

    assert [(c.heading_path, c.content(document.text)) for c in chunks] == [
        (("front matter",), "Contents\n1 Scope 6\n1.1 Detail 6"),
        (("1 Scope",), "1 Scope"),
        (("1 Scope", "1.1 Detail follows."), "1.1 Detail follows."),
    ]


GLOSSARY_FULL = {
    **GLOSSARY,
    "letter_pattern": r"^\[\s*[A-Z]\s*\]$",
    "abbreviation_pattern": r"^\(?[A-Z][A-Z0-9&/\-]{0,9}\)?$",
    "annex": {
        "pattern": r"^Annex A\b",
        "min_size": 14.0,
        "clause_pattern": STANDARD["clause_pattern"],
        "top_level_min_size": 11.0,
    },
    "record": {"pattern": r"^Amendment record", "min_size": 14.0},
}


def test_letter_headings_are_markers_not_terms_and_abbreviations_stay_with_their_term() -> None:
    document = _doc(
        ("[ V ]", True, 12.0),
        ("victim assistance", True, 10.0),
        ("VA", True, 10.0),
        ("help for victims.", False, 10.0),
        ("[ W ]", True, 12.0),
        ("workplace", True, 10.0),
        ("a place of work.", False, 10.0),
    )

    chunks = chunk_document(document, GLOSSARY_FULL, words, LIMIT)

    assert [(c.heading_path, c.content(document.text)) for c in chunks] == [
        (("Terms", "victim assistance"), "victim assistance\nVA\nhelp for victims."),
        (("Terms", "workplace"), "workplace\na place of work."),
    ]


def test_annex_a_is_numbered_with_its_heading_first_and_the_amendment_record_is_its_own_unit() -> None:
    document = _doc(
        ("workplace", True, 10.0),
        ("a place of work.", False, 10.0),
        ("Annex A Guidance", True, 14.0),
        ("1 Purpose", True, 11.0),
        ("The purpose.", False, 10.0),
        ("2 Terms", True, 11.0),
        ("2.1", True, 11.0),
        ("term", False, 10.0),
        ("defined.", False, 10.0),
        ("Amendment record", True, 14.0),
        ("1 1 June 2013 added terms", False, 10.0),
    )

    chunks = chunk_document(document, GLOSSARY_FULL, words, LIMIT)

    assert [c.heading_path for c in chunks] == [
        ("Terms", "workplace"),
        ("Annex A Guidance",),
        ("Annex A Guidance", "1 Purpose"),
        ("Annex A Guidance", "2 Terms"),
        ("Annex A Guidance", "2 Terms", "2.1 term"),
        ("Amendment record",),
    ]
    assert chunks[-1].content(document.text) == "Amendment record\n1 1 June 2013 added terms"


def test_an_amendment_record_over_the_limit_is_split_at_amendment_numbers_in_sequence() -> None:
    # A wrong cut at the stray line "3 June noted" would make a chunk start with it.
    rows = [
        ("Amendment record", True, 14.0),
        ("1 5 June 2013 added mine terms one two", False, 10.0),
        ("3 June noted", False, 10.0),
        ("2 7 May 2015 changed survey terms", False, 10.0),
        ("3 9 July 2016 deleted old terms", False, 10.0),
    ]
    document = _doc(("workplace", True, 10.0), *rows)

    chunks = [
        c for c in chunk_document(document, GLOSSARY_FULL, words, LIMIT) if c.heading_path == ("Amendment record",)
    ]

    assert [c.content(document.text).splitlines()[0] for c in chunks] == [
        "Amendment record",
        "1 5 June 2013 added mine terms one two",
        "2 7 May 2015 changed survey terms",
        "3 9 July 2016 deleted old terms",
    ]
    assert all(c.token_count <= LIMIT for c in chunks)


REPORT_NOTES = {**REPORT, "notes": {"first_pattern": r"^1\s+\S", "expected": 3}}


def test_notes_are_one_chunk_each_and_start_only_at_the_next_expected_number() -> None:
    document = _doc(
        ("REMOVED",),
        ("5 c) do this.",),
        ("1 See Section 9, below.",),
        ("2 A log:",),
        ("9.9.91 two injured",),
        ("2 deaths later",),
        ("3 Last note.",),
    )

    chunks = chunk_document(document, REPORT_NOTES, words, 40)

    assert [(c.heading_path, c.content(document.text)) for c in chunks] == [
        (("REMOVED",), "REMOVED\n5 c) do this."),
        (("notes", "note 1"), "1 See Section 9, below."),
        (("notes", "note 2"), "2 A log:\n9.9.91 two injured\n2 deaths later"),
        (("notes", "note 3"), "3 Last note."),
    ]


def test_missing_note_numbers_are_reported_not_guessed(caplog) -> None:
    document = _doc(("REMOVED",), ("1 First.",), ("3 Third.",))

    with caplog.at_level("WARNING", logger="landrelease_llm.prose.chunking"):
        chunks = chunk_document(document, REPORT_NOTES, words, 40)

    assert [c.heading_path for c in chunks][-1] == ("notes", "note 1")
    assert "notes: 1 of 3 found; missing [2, 3]" in caplog.text


def test_the_limit_is_measured_on_the_masked_text_when_names_are_masked() -> None:
    document = _doc(("Al met Al.",))
    spans = [(0, 2, "[PERSON-1]"), (7, 9, "[PERSON-1]")]

    def characters(text: str) -> int:
        return len(text)

    chunks = chunk_document(document, NUMBERED, characters, 12, spans)

    assert len(chunks) > 1
    assert all(c.token_count <= 12 for c in chunks)
    assert sum(len(c.content(document.text).split()) for c in chunks) == 3

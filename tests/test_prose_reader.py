# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Reading a prose PDF into one normalised text with pages, lines and fonts.

Synthetic PDFs only, built in `pdf_fixture`; no source content. No database.
"""

import hashlib
import logging
from pathlib import Path

import pytest
from pdf_fixture import make_pdf

from landrelease_llm.database import ConfigError
from landrelease_llm.prose.reader import documents_dir, normalise_line, read_pdf


def _write(tmp_path: Path, pages: list[list[tuple[str, bool, int]]], **kwargs: object) -> Path:
    path = tmp_path / "doc.pdf"
    path.write_bytes(make_pdf(pages, **kwargs))
    return path


def _body(*texts: str) -> list[tuple[str, bool, int]]:
    return [(text, False, 10) for text in texts]


def test_documents_directory_comes_from_env_or_is_refused(tmp_path: Path) -> None:
    assert documents_dir({"DOCUMENTS_DIR": str(tmp_path)}) == tmp_path
    with pytest.raises(ConfigError) as excinfo:
        documents_dir({})
    assert "DOCUMENTS_DIR" in str(excinfo.value)


def test_the_checksum_is_taken_over_the_bytes_read(tmp_path: Path) -> None:
    path = _write(tmp_path, [_body("One line.")])

    document = read_pdf(path)

    assert (document.file_name, document.sha256) == ("doc.pdf", hashlib.sha256(path.read_bytes()).hexdigest())


def test_every_character_has_its_page(tmp_path: Path) -> None:
    document = read_pdf(_write(tmp_path, [_body("First page."), _body("Second page.")]))

    assert document.text == "First page.\nSecond page."
    assert document.page_of(document.text.index("First")) == 1
    assert document.page_of(document.text.index("Second")) == 2
    assert document.page_starts == [0, len("First page.\n")]


def test_a_line_end_hyphen_is_removed_when_the_joined_word_occurs_elsewhere(tmp_path: Path) -> None:
    document = read_pdf(_write(tmp_path, [_body("The demi-", "ning team left.", "Demining is slow.")]))

    assert document.text == "The demining team left.\nDemining is slow."


def test_a_line_end_hyphen_is_kept_when_the_hyphenated_word_occurs_elsewhere(tmp_path: Path) -> None:
    document = read_pdf(_write(tmp_path, [_body("An anti-", "personnel mine.", "Each anti-personnel device.")]))

    assert document.text == "An anti-personnel mine.\nEach anti-personnel device."


def test_a_line_end_hyphen_is_removed_when_neither_form_occurs_elsewhere(tmp_path: Path) -> None:
    document = read_pdf(_write(tmp_path, [_body("A clear-", "ance report.")]))

    assert document.text == "A clearance report."


def test_a_word_hyphenated_across_a_page_break_keeps_each_part_on_its_page(tmp_path: Path) -> None:
    document = read_pdf(_write(tmp_path, [_body("The demi-"), _body("ning team.", "Demining again.")]))

    assert document.text == "The demining team.\nDemining again."
    assert document.page_of(document.text.index("demi")) == 1
    assert document.page_of(document.text.index("ning team")) == 2


def test_normalise_line_expands_ligatures_turns_no_break_spaces_and_collapses_runs() -> None:
    assert normalise_line("  ﬁeld  office   report ") == "field office report"
    assert normalise_line("Lat: 36 12’34.5” N") == "Lat: 36 12’34.5” N"


def test_lines_keep_their_page_font_weight_and_size(tmp_path: Path) -> None:
    document = read_pdf(_write(tmp_path, [[("REMOVED", True, 14), ("Area: open ground", False, 10)]]))

    assert [(line.text(document.text), line.page, line.bold, line.size) for line in document.lines] == [
        ("REMOVED", 1, True, 14.0),
        ("Area: open ground", 1, False, 10.0),
    ]


def test_images_are_skipped_counted_and_logged_per_page(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = _write(tmp_path, [_body("Text."), _body("Map page.")], image_pages=frozenset({2}))

    with caplog.at_level(logging.INFO, logger="landrelease_llm.prose.reader"):
        document = read_pdf(path)

    assert document.images == 1
    assert "doc.pdf page 2: 1 image skipped" in caplog.text


def test_a_page_without_text_keeps_the_pages_after_it_in_order(tmp_path: Path) -> None:
    path = _write(tmp_path, [_body("First page."), [], _body("Third page.")], image_pages=frozenset({2}))

    document = read_pdf(path)

    assert document.page_starts == [0, len("First page.\n"), len("First page.\n")]
    assert document.page_of(document.text.index("Third")) == 3


def test_a_capitalised_continuation_is_joined_with_its_hyphen_kept(tmp_path: Path) -> None:
    document = read_pdf(_write(tmp_path, [_body("During the Iran-", "PLACE war.")]))

    assert document.text == "During the Iran-PLACE war."


@pytest.mark.parametrize(
    "first_line",
    ["A long pause --", "An open item -", "Surveyed in 1990-"],
)
def test_a_dash_or_a_hyphen_after_a_space_or_a_digit_is_never_joined(tmp_path: Path, first_line: str) -> None:
    document = read_pdf(_write(tmp_path, [_body(first_line, "Then more.")]))

    assert document.text == f"{first_line}\nThen more."


def test_a_running_header_and_page_numbers_are_removed_and_pages_kept(tmp_path: Path) -> None:
    header = ("IMAS 04.10 Second Edition", False, 9)
    pages = [
        [header, *_body("Body one.", "1")],
        [header, *_body("Body two.", "2")],
        [header, *_body("Body three.", "3")],
    ]

    document = read_pdf(_write(tmp_path, pages))

    assert document.text == "Body one.\nBody two.\nBody three."
    assert [document.page_of(document.text.index(f"Body {n}")) for n in ("one", "two", "three")] == [1, 2, 3]


def test_a_repeated_line_inside_the_page_and_a_number_inside_the_text_stay(tmp_path: Path) -> None:
    pages = [_body("Intro one.", "Findings:", "12", "End one."), _body("Intro two.", "Findings:", "End two.")]

    document = read_pdf(_write(tmp_path, pages))

    assert document.text == "Intro one.\nFindings:\n12\nEnd one.\nIntro two.\nFindings:\nEnd two."

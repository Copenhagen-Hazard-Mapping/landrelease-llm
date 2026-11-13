# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Reading a prose PDF into one normalised text with pages, lines and fonts.

Synthetic PDFs only, built in `pdf_fixture`; no source content. No database.
"""

import hashlib
import logging
import random
import re
import time
from pathlib import Path

import pytest
from pdf_fixture import make_pdf

from landrelease_llm.database import ConfigError
from landrelease_llm.prose.reader import (
    HyphenDecision,
    _assemble,
    _hyphen_word,
    _RawLine,
    documents_dir,
    hyphen_decision,
    load_joined_words,
    normalise_line,
    read_pdf,
)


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


def test_a_line_end_hyphen_is_kept_when_the_joined_word_occurs_nowhere_else(tmp_path: Path) -> None:
    """Changed with Q2 (owner, 2026-10-06): the hyphen stays unless the joined word occurs elsewhere. Before, a
    word broken by typesetting and occurring once (`clear-` + `ance`) was joined; now it keeps the hyphen, and the
    owner's list of words joined without a hyphen rejoins it."""
    path = _write(tmp_path, [_body("A clear-", "ance report.")])

    assert read_pdf(path).text == "A clear-ance report."
    assert read_pdf(path, joined_words={"clearance"}).text == "A clearance report."


def test_a_word_hyphenated_across_a_page_break_keeps_each_part_on_its_page(tmp_path: Path) -> None:
    document = read_pdf(_write(tmp_path, [_body("The demi-"), _body("ning team.", "Demining again.")]))

    assert document.text == "The demining team.\nDemining again."
    assert document.page_of(document.text.index("demi")) == 1
    assert document.page_of(document.text.index("ning team")) == 2


def test_normalise_line_expands_ligatures_turns_no_break_spaces_and_collapses_runs() -> None:
    assert normalise_line("  ﬁeld  office   report ") == "field office report"
    assert normalise_line("Lat: 36 12’34.5” N") == "Lat: 36 12’34.5” N"


def test_lines_keep_their_page_font_weight_and_size(tmp_path: Path) -> None:
    document = read_pdf(_write(tmp_path, [[("3. SURVEYED AREAS", True, 14), ("Area: open ground", False, 10)]]))

    assert [(line.text(document.text), line.page, line.bold, line.size) for line in document.lines] == [
        ("3. SURVEYED AREAS", 1, True, 14.0),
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
    document = read_pdf(_write(tmp_path, [_body("During the Yedland-", "Zedland war.")]))

    assert document.text == "During the Yedland-Zedland war."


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


def test_a_line_is_bold_only_when_every_visible_character_is(tmp_path: Path) -> None:
    """A2 (owner, 2026-10-06): a definition line that starts with a bold cross-reference is not bold."""
    lines = [
        ([("hazardous area", True), (" or cross lanes inside it.", False)], False, 10),
        ([("mine", True), (" ", False), ("action", True)], False, 10),
        ("suspected hazardous area", True, 10),
    ]

    document = read_pdf(_write(tmp_path, [lines]))

    assert [(line.text(document.text), line.bold) for line in document.lines] == [
        ("hazardous area or cross lanes inside it.", False),
        ("mine action", True),
        ("suspected hazardous area", True),
    ]


# The 17 line-end hyphen joins of the three documents (session, 2026-10-06): before and after the hyphen, the
# result of P3's rule, and the result of Q2's rule. No unhyphenated joined word occurs elsewhere in its document.
JOINS = [
    ("government", "controlled", "government-controlled", "government-controlled"),
    ("heavily", "fortified", "heavilyfortified", "heavily-fortified"),
    ("man's", "land", "sland", "man's-land"),
    ("long", "term", "long-term", "long-term"),
    ("government", "controlled", "government-controlled", "government-controlled"),
    ("government", "controlled", "government-controlled", "government-controlled"),
    ("anti", "tank", "anti-tank", "anti-tank"),
    ("sub", "divisions", "sub-divisions", "sub-divisions"),  # invented in place of a word the guard refuses
    ("school", "based", "schoolbased", "school-based"),
    ("non", "governmental", "non-governmental", "non-governmental"),
    ("under", "writing", "underwriting", "under-writing"),
    ("non", "binding", "nonbinding", "non-binding"),
    ("Non", "permissive", "Non-permissive", "Non-permissive"),
    ("pre", "surveyed", "presurveyed", "pre-surveyed"),
    ("non", "conforming", "nonconforming", "non-conforming"),
    ("re", "dissemination", "re-dissemination", "re-dissemination"),
    ("re", "developed", "redeveloped", "re-developed"),
]


@pytest.mark.parametrize(("before", "after", "old", "new"), JOINS, ids=[f"{j[2]}->{j[3]}" for j in JOINS])
def test_the_17_joins_keep_their_hyphen_when_the_joined_word_occurs_nowhere_else(
    before: str, after: str, old: str, new: str
) -> None:
    assert hyphen_decision(before, after, vocabulary=set(), joined_words=set()) == (new, "hyphen kept")


def test_the_owners_list_comes_first_and_a_joined_word_found_elsewhere_drops_the_hyphen() -> None:
    assert hyphen_decision("under", "writing", {"under-writing"}, {"underwriting"}) == (
        "underwriting",
        "joined-words list",
    )
    assert hyphen_decision("demi", "ning", {"demining"}, set()) == ("demining", "joined word elsewhere")


def test_an_apostrophe_belongs_to_the_word_before_the_hyphen(tmp_path: Path) -> None:
    document = read_pdf(_write(tmp_path, [_body("Mines in the no-man's-", "land between the lines.")]))

    assert document.text == "Mines in the no-man's-land between the lines."


def test_every_hyphen_decision_is_recorded_with_its_page_parts_rule_and_result(tmp_path: Path) -> None:
    """A6 (owner, 2026-10-06): the decisions go to a report, so new documents can be reviewed."""
    pages = [
        _body("A clear-", "ance report."),
        _body("The demi-", "ning team.", "Demining again.", "During the Yedland-", "Zedland war."),
    ]

    document = read_pdf(_write(tmp_path, pages))

    assert document.hyphenation == (
        HyphenDecision(1, "clear", "ance", "hyphen kept", "clear-ance"),
        HyphenDecision(2, "demi", "ning", "joined word elsewhere", "demining"),
        HyphenDecision(2, "Yedland", "Zedland", "capitalised continuation", "Yedland-Zedland"),
    )


def test_the_committed_joined_words_list_holds_lower_case_words_once_each() -> None:
    """The owner's list (Q2): empty until the owner's review (A1); each entry a word, lower case, once."""
    words = load_joined_words()

    assert isinstance(words, list)
    assert all(isinstance(w, str) and w == w.lower() and w.isalpha() for w in words)
    assert len(words) == len(set(words))


def test_a_hyphen_decision_carries_the_page_of_the_break_not_of_the_words_first_occurrence(tmp_path: Path) -> None:
    """Owner's review, 2026-10-06: `review.md` showed the page of a word's first occurrence; A6 needs the break."""
    pages = [_body("An anti-tank line on page one."), _body("Filler."), _body("Each anti-", "tank mine on page three.")]

    document = read_pdf(_write(tmp_path, pages))

    assert document.hyphenation == (HyphenDecision(3, "anti", "tank", "hyphen kept", "anti-tank"),)


def test_a_letter_hyphen_line_end_before_a_digit_joins_keeping_the_hyphen(tmp_path: Path) -> None:
    """F6 (owner, 2026-10-06): `VS-` + `50` is the designation `VS-50`, recorded as a digit continuation."""
    document = read_pdf(_write(tmp_path, [_body("Some VS-", "50 mines and a POMZ-", "2 fuse.")]))

    assert document.text == "Some VS-50 mines and a POMZ-2 fuse."
    assert document.hyphenation == (
        HyphenDecision(1, "VS", "50", "digit continuation", "VS-50"),
        HyphenDecision(1, "POMZ", "2", "digit continuation", "POMZ-2"),
    )


# M-25: the line-end hyphen found without a scan of the whole text

#: The search `_hyphen_join` used before M-25, kept to compare against.
OLD_HYPHEN_END = re.compile("([A-Za-z][A-Za-z'’]*)-$")


def test_a_long_letter_line_followed_by_short_lines_assembles_in_under_a_second() -> None:
    """M-25: the old search rescanned the whole text from every letter of a long run, once per line."""
    lines = [_RawLine("a" * 20_000, 1, False, 10.0), *[_RawLine("short line", 1, False, 10.0)] * 1_000]
    started = time.perf_counter()
    text = _assemble(lines, 1, set())[0]
    assert time.perf_counter() - started < 1.0
    assert text.count("\n") == 1_000


def test_the_hyphen_word_is_found_exactly_as_the_old_search_found_it() -> None:
    """Differential: random strings of up to 30 characters over letters, both apostrophes, hyphen, space and newline;
    the same word and hyphen, or none, including `$` before a final newline."""
    alphabet = "aBz'’- \n"
    generator = random.Random(20261111)
    endings = 0
    for _ in range(50_000):
        text = "".join(generator.choice(alphabet) for _ in range(generator.randint(0, 30)))
        old = OLD_HYPHEN_END.search(text)
        assert _hyphen_word(text, 0) == (None if old is None else old.span(1)), repr(text)
        endings += bool(old) and text.endswith("\n")
    assert endings  # the final-newline case was met


def test_the_hyphen_word_is_looked_for_on_the_last_line_only() -> None:
    assert _hyphen_word("mine-\nclearance", 6) is None
    assert _hyphen_word("first line\nmine-", 11) == (11, 15)
    assert _hyphen_word("first line\nab'cd-", 11) == (11, 16)

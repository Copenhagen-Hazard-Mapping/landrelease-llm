# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Masking personal names: the candidate finder, the reviewed names file, and the masking itself.

Synthetic text only — every name here is invented. No database.
"""

import logging
from pathlib import Path

import pytest

from landrelease_llm.database import ConfigError
from landrelease_llm.prose.masking import (
    find_candidates,
    load_names,
    mask,
    masked_content,
    names_file,
    write_candidates,
)

PATTERNS = [
    r"\b([A-Z][a-z'’\-]+(?:\s+[A-Z][a-z'’\-]+){1,3}),?\s+(?:aged\s+)?\d{1,2}(?:\s+years(?:\s+old)?)?,?\s+from\b"
]
REPORT = (
    "Karim Aziz, 25, from Zedbrook stepped on a mine. Leyla Omar, aged 9, from Zedcombe lost a leg. "
    "Karim Aziz later spoke to us; Karim said the field was unmarked. Field Survey Office, 1992, from Zedmoor."
)


def test_the_names_file_comes_from_env_or_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "names.txt"
    assert names_file({"MASK_NAMES_FILE": str(path)}) == path
    with pytest.raises(ConfigError) as excinfo:
        names_file({})
    assert "MASK_NAMES_FILE" in str(excinfo.value)


@pytest.mark.parametrize("inside", ["names.txt", "tests/names.txt", "src/../names.txt"])
def test_a_names_file_inside_the_repository_is_refused_naming_the_key_not_the_path(
    inside: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As `PRIVATE_RULES_DIR` (owner, 2026-11-11): the names file stays outside the repository."""
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(repo)
    for value in (inside, str(repo / inside)):
        with pytest.raises(ConfigError) as excinfo:
            names_file({"MASK_NAMES_FILE": value})
        message = str(excinfo.value)
        assert message == "MASK_NAMES_FILE lies inside the repository; the names file stays outside it"
        assert str(repo) not in message and "names.txt" not in message


def test_the_finder_takes_names_from_the_reports_regular_patterns_in_order_of_first_appearance() -> None:
    assert find_candidates(REPORT, PATTERNS) == ["Karim Aziz", "Leyla Omar"]


def test_candidates_are_written_one_per_line_and_only_their_count_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "masking" / "names.txt"

    with caplog.at_level(logging.DEBUG):
        written = write_candidates(path, ["Karim Aziz", "Leyla Omar"])

    assert written == 2
    assert path.read_text(encoding="utf-8") == "Karim Aziz\nLeyla Omar\n"
    output = caplog.text + capsys.readouterr().out
    assert "2" in caplog.text
    assert "Karim" not in output and "Leyla" not in output


def test_an_existing_names_file_is_refused_naming_its_path(tmp_path: Path) -> None:
    path = tmp_path / "names.txt"
    path.write_text("Reviewed Name\n", encoding="utf-8")

    with pytest.raises(FileExistsError) as excinfo:
        write_candidates(path, ["Karim Aziz"])

    assert str(path) in str(excinfo.value)
    assert path.read_text(encoding="utf-8") == "Reviewed Name\n"


def test_the_reviewed_file_skips_blanks_and_comments_and_groups_variants_of_one_person(tmp_path: Path) -> None:
    path = tmp_path / "names.txt"
    path.write_text("# reviewed by the owner\n\nKarim Aziz | Karim\n  Leyla Omar  \nKarim Aziz\n", encoding="utf-8")

    assert load_names(path) == [["Karim Aziz", "Karim"], ["Leyla Omar"]]


def test_masking_gives_each_person_one_stable_token_by_first_appearance() -> None:
    masked, spans = mask(REPORT, [["Leyla Omar"], ["Karim Aziz", "Karim"]])

    assert masked == (
        "[PERSON-1], 25, from Zedbrook stepped on a mine. [PERSON-2], aged 9, from Zedcombe lost a leg. "
        "[PERSON-1] later spoke to us; [PERSON-1] said the field was unmarked. Field Survey Office, 1992, from Zedmoor."
    )
    assert [(REPORT[s:e], token) for s, e, token in spans] == [
        ("Karim Aziz", "[PERSON-1]"),
        ("Leyla Omar", "[PERSON-2]"),
        ("Karim Aziz", "[PERSON-1]"),
        ("Karim", "[PERSON-1]"),
    ]


def test_a_name_is_masked_only_as_a_whole_word() -> None:
    masked, _ = mask("Ali met Alia and Ali’s brother.", [["Ali"]])

    assert masked == "[PERSON-1] met Alia and [PERSON-1]’s brother."


def test_a_chunk_is_masked_from_its_source_span_and_holds_no_name() -> None:
    _, spans = mask(REPORT, [["Karim Aziz", "Karim"], ["Leyla Omar"]])
    start = REPORT.index("Leyla")
    end = REPORT.index("the field")

    content = masked_content(REPORT, spans, start, end)

    assert content == "[PERSON-2], aged 9, from Zedcombe lost a leg. [PERSON-1] later spoke to us; [PERSON-1] said "
    assert all(name not in content for name in ("Karim", "Leyla", "Aziz", "Omar"))


def test_a_name_across_a_chunk_boundary_is_masked_on_both_sides() -> None:
    _, spans = mask(REPORT, [["Karim Aziz"]])
    cut = REPORT.index("Aziz")

    assert masked_content(REPORT, spans, 0, cut).startswith("[PERSON-1]")
    assert masked_content(REPORT, spans, cut, cut + 12).startswith("[PERSON-1]")


def test_the_private_rules_name_the_report_and_a_pattern_that_finds_the_synthetic_names() -> None:
    from landrelease_llm.prose.masking import load_masking_rules

    rules = load_masking_rules()

    assert rules["document"] == "synthetic-report.pdf"
    assert find_candidates(REPORT, rules["candidate_patterns"]) == ["Karim Aziz", "Leyla Omar"]

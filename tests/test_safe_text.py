# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Text from documents, models and reference data, made safe where it is shown: the owner's review CSVs (M-23) and
the terminal (M-24). The helpers in `safe_text`, then every place that applies them.

No database, no network: the record functions, the model and the transport are stand-ins.
"""

import csv
import io
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from landrelease_llm import safe_text
from landrelease_llm.answer import llm, smoke, terminal
from landrelease_llm.answer.answer import Prepared
from landrelease_llm.answer.llm import ChatSettings, FakeChatModel, Message, Reply
from landrelease_llm.answer.prompt import Source
from landrelease_llm.extraction.disagreements import COLUMNS as DISAGREEMENT_COLUMNS
from landrelease_llm.extraction.disagreements import write_disagreements
from landrelease_llm.extraction.outputs import COLUMNS, csv_row, write_extraction_csv
from landrelease_llm.extraction.review import NO_MATCH_COLUMNS, REVIEW_COLUMNS, write_no_match_places, write_review
from landrelease_llm.extraction.scoring import Item
from landrelease_llm.prose import ingest
from landrelease_llm.retrieval import grade
from landrelease_llm.retrieval.ask import format_row
from landrelease_llm.retrieval.grade import ChunkView
from landrelease_llm.retrieval.search import Hit

ATTRIBUTION = ("synthetic source", {"book.xlsx": "ab" * 32})
FORMULA = '=HYPERLINK("https://example.invalid","x")'
CLEAR = "\x1b[2J"
OSC52 = "\x1b]52;c;ZXZpbA==\x07"
OVERRIDE = "\u202e"
CONTROLS = f"a{CLEAR}b{OSC52}c{OVERRIDE}d"
ESCAPED = "a\\x1b[2Jb\\x1b]52;c;ZXZpbA==\\x07c\\u202ed"
ARABIC = "\u0625\u0632\u0627\u0644\u0629 \u0627\u0644\u0623\u0644\u063a\u0627\u0645"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _item(**changes: Any) -> Item:
    values = {
        "event_id": "e-1",
        "field": "legacy_ordnance",
        "reference": "no",
        "reference_reason": None,
        "model": "yes",
        "model_reason": None,
        "outcome": "wrong",
        "confidence": "high",
        "evidence": "quoted",
    }
    return Item(**(values | changes))


# csv_safe (M-23)


@pytest.mark.parametrize("lead", ["=", "+", "-", "@", "\t", "\r"])
def test_a_string_starting_a_formula_gets_a_leading_apostrophe(lead: str) -> None:
    assert safe_text.csv_safe(f"{lead}1") == f"'{lead}1"


@pytest.mark.parametrize("value", [-0.25, -3, 3, 0.0, None, "", "plain", "a=b", "'=already"])
def test_numbers_none_and_other_strings_are_returned_unchanged(value: object) -> None:
    assert safe_text.csv_safe(value) == value
    assert type(safe_text.csv_safe(value)) is type(value)


def test_a_number_held_as_a_string_gets_the_prefix_like_any_other_string() -> None:
    assert safe_text.csv_safe("-1") == "'-1"


def test_review_csv_prefixes_a_formula_in_the_evidence(tmp_path: Path) -> None:
    path = tmp_path / "review.csv"
    write_review(path, [_item(evidence=FORMULA)], {"mine": ["e-1"]}, {"e-1": "t-1"}, ATTRIBUTION)
    assert _rows(path)[0]["evidence"] == f"'{FORMULA}"


def test_no_match_places_csv_prefixes_a_formula_as_written_and_keeps_an_int_count(tmp_path: Path) -> None:
    path = tmp_path / "no_match_places.csv"
    write_no_match_places(path, {("place_as_written", "@SUM(1+1)"): 3}, ATTRIBUTION)
    row = _rows(path)[0]
    assert (row["as_written"], row["count"]) == ("'@SUM(1+1)", "3")


def test_disagreements_csv_prefixes_a_formula_in_the_evidence(tmp_path: Path) -> None:
    path = tmp_path / "disagreements.csv"
    write_disagreements(path, [_item(evidence="+1")], "run-1", *ATTRIBUTION)
    assert _rows(path)[0]["evidence"] == "'+1"


def test_an_int_cell_of_minus_three_is_written_without_the_prefix(tmp_path: Path) -> None:
    path = tmp_path / "no_match_places.csv"
    write_no_match_places(path, {("place_as_written", "-1"): -3}, ATTRIBUTION)
    row = _rows(path)[0]
    assert (row["as_written"], row["count"]) == ("'-1", "-3")


def test_the_attribution_cells_are_prefixed_too_and_the_headers_stay_as_they_are(tmp_path: Path) -> None:
    attribution = ("=source", {"book.xlsx": "ab" * 32})
    write_review(tmp_path / "r.csv", [_item()], {"mine": ["e-1"]}, {"e-1": "t-1"}, attribution)
    write_no_match_places(tmp_path / "n.csv", {("place_as_written", "x"): 1}, attribution)
    write_disagreements(tmp_path / "d.csv", [_item()], "run-1", *attribution)
    for name, columns in (("r.csv", REVIEW_COLUMNS), ("n.csv", NO_MATCH_COLUMNS), ("d.csv", DISAGREEMENT_COLUMNS)):
        with (tmp_path / name).open(encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle))
        assert header[: len(columns)] == list(columns)
        assert _rows(tmp_path / name)[0]["source"] == "'=source"


def test_extraction_csv_is_byte_identical_to_the_plain_csv_writer(tmp_path: Path) -> None:
    """4d: no prefix in `extraction.csv`, which code reads back; a formula-like cell stays as written."""
    line = {
        "event_id": "-1",
        "run_id": "=run",
        "status": "extracted",
        "fields": {"killed": {"value": -3, "confidence": "high"}},
        "place": {"status": "@resolved", "reason": "+no_match"},
        "event_class": None,
        "event_class_confidence": None,
    }
    path = tmp_path / "extraction.csv"
    write_extraction_csv(path, [line], ATTRIBUTION[1], ATTRIBUTION[0])
    plain = io.StringIO(newline="")
    writer = csv.DictWriter(plain, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerow(csv_row(line, ATTRIBUTION[1], ATTRIBUTION[0]))
    assert path.read_bytes() == plain.getvalue().encode("utf-8")
    assert "'" not in path.read_text(encoding="utf-8")


# terminal_safe (M-24)


def test_control_sequences_and_a_bidi_override_are_written_as_escapes() -> None:
    assert safe_text.terminal_safe(CONTROLS) == ESCAPED


def test_arabic_text_line_breaks_and_tabs_are_unchanged() -> None:
    text = f"{ARABIC}\nline two\tcolumn"
    assert safe_text.terminal_safe(text) == text


def _source(**view: str) -> Source:
    parts = {"title": "Title", "heading": "Heading", "content": "Body"} | view
    chunk = ChunkView(1, parts["title"], (parts["heading"],), 1, 1, parts["content"])
    return Source(n=1, score=0.1, view=chunk, sensitivity="public")


@pytest.mark.parametrize("part", ["title", "heading", "content"])
def test_ask_answer_source_lines_escape_a_title_heading_and_content(part: str) -> None:
    prepared = Prepared("q", "en", "rrf", (_source(**{part: CONTROLS}),), (Message("user", "q"),), "Not.")
    line = terminal._source_line(prepared.sources[0])
    assert ESCAPED in line and "\x1b" not in line and OVERRIDE not in line


def test_ask_answer_streams_a_model_piece_escaped_and_keeps_arabic_and_line_breaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(terminal, "record_answer", lambda *args: 17)
    written: list[str] = []
    prepared = Prepared("q", "en", "rrf", (_source(),), (Message("user", "q"),), "Not.")
    fake = FakeChatModel([CONTROLS, f"\n{ARABIC}\n"])
    assert terminal.run(None, prepared, fake, None, written.append, iter([1.0, 2.0]).__next__) == 0
    assert written[:2] == [ESCAPED, f"\n{ARABIC}\n"]


def test_ask_rows_escape_a_title_heading_and_content() -> None:
    row = format_row(1, Hit(1, 0.5), ChunkView(1, CONTROLS, (CONTROLS,), 1, 1, CONTROLS))
    assert row.count(ESCAPED) == 3 and "\x1b" not in row


def test_grading_shows_a_chunk_escaped_keeping_its_line_breaks(capsys: pytest.CaptureFixture[str]) -> None:
    grade._show(f"[1/1] {CONTROLS}\n{ARABIC}\n")
    assert capsys.readouterr().out == f"[1/1] {ESCAPED}\n{ARABIC}\n\n"


def test_the_smoke_report_escapes_the_model_name_the_api_returned() -> None:
    assert smoke.report(Reply("Red.", CONTROLS, 1, 1, "stop"))[0] == f"model: {ESCAPED}"


class _Refusing:
    def __init__(self, settings: object) -> None:
        pass

    def stream(self, messages: object) -> object:
        error = llm.ChatError("mistral: HTTP 400")
        error.provider_message = CONTROLS
        raise error

    def close(self) -> None:
        pass


def test_the_smoke_command_prints_the_providers_message_escaped(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_MODEL", "mistral-large-4-0")
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-FAKE-smoke")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.mistral.ai/v1")  # no default since M-11
    monkeypatch.setattr(smoke, "OpenAICompatibleChatModel", _Refusing)
    assert smoke.main([]) == 1
    assert capsys.readouterr().err == f"failed: mistral: HTTP 400\nprovider's message: {ESCAPED}\n"


def test_the_chat_reply_debug_line_escapes_the_model_name(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    environ = {
        "LLM_BASE_URL": "https://api.mistral.ai/v1",
        "LLM_MODEL": "mistral-large-4-0",
        "MISTRAL_API_KEY": "sk-FAKE-debug",
    }
    settings = ChatSettings.from_environment(environ, tmp_path / ".env")
    payload = {
        "model": CONTROLS,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Red."}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    caplog.set_level(logging.DEBUG, logger=llm.__name__)
    llm.OpenAICompatibleChatModel(settings, transport=transport).complete([Message("user", "q")])
    shown = [record.getMessage() for record in caplog.records if record.getMessage().startswith("chat reply")]
    assert shown == [f"chat reply: {ESCAPED}, 1 + 1 tokens"]


class _Stop(Exception):
    pass


def test_ingest_logs_a_reader_issue_escaped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(ingest, "documents_dir", lambda env: tmp_path)
    monkeypatch.setattr(ingest, "load_joined_words", list)
    monkeypatch.setattr(ingest, "load_marker_exceptions", dict)
    monkeypatch.setattr(ingest, "read_source", lambda *args: (object(), [f"issue {CONTROLS}"]))

    def stop(*args: object) -> None:
        raise _Stop

    monkeypatch.setattr(ingest, "chunk_document", stop)
    caplog.set_level(logging.WARNING, logger=ingest.__name__)
    with pytest.raises(_Stop):
        ingest._prepare({"file": "synthetic.pdf", "chunking": {}, "masking": False}, {}, len, 10)
    assert [record.getMessage() for record in caplog.records] == [f"synthetic.pdf: issue {ESCAPED}"]


def test_a_lone_carriage_return_is_escaped_so_it_cannot_overwrite_a_printed_line() -> None:
    assert safe_text.terminal_safe("total 3\rtotal 9") == "total 3\\rtotal 9"
    assert safe_text.terminal_safe("one\r\ntwo") == "one\\r\ntwo"

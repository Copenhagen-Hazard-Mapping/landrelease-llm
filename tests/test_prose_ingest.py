# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The ingestion refuses a report whose sections or items break their numbering (F9; owner, 2026-10-07).

Synthetic PDFs only. Everything the ingestion would reach outside — `.env`, the tokenizer, the database, the report
directory — is replaced here; opening a database connection or writing the hyphen report fails the test, so
"nothing stored" is shown without a database.
"""

from pathlib import Path

import pytest
from pdf_fixture import make_pdf

from landrelease_llm import limits
from landrelease_llm.prose import ingest

RULE = {
    "kind": "report",
    "front_matter": "front matter",
    "section_pattern": r"^[A-Z]\.\s+.*Governorate$",
    "entry_marker": "Ref:",
    "field_labels": ["Area:", "Findings:"],
    "context_field": "Area:",
    "chapter_size": 12.0,
    "chapters": 3,
    "items_under": 3,
    "items": 4,
    "notes": {"first_pattern": r"^1\s+\S", "expected": 1},
}
LINES = [
    ("1. SUMMARY", True, 12),
    ("Mines were sown.", False, 12),
    ("2. CONTEXT", True, 12),
    ("Casualties rose.", False, 12),
    ("3. RECOMMENDATIONS", True, 12),
    ("1. TRAINING", True, 12),
    ("Educate.", False, 12),
    ("2. MARKING", True, 12),
    ("Mark.", False, 12),
    ("3. ERADICATION", True, 12),
    ("Clear.", False, 12),
    ("4. SUPPORT", True, 12),
    ("Support.", False, 12),
    ("1 First note.", False, 10),
]


def _meta(name: str) -> dict:
    return {
        "file": name,
        "title": "A synthetic report",
        "doc_type": "vocab-document-type:report",
        "lang": "en",
        "sensitivity": "public",
        "source_org": "A publisher",
        "data_terms": "publisher's copyright",
        "masking": False,
        "chunking": RULE,
    }


def _never(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("nothing may be written for a refused document")


def _setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broken: str) -> None:
    """A complete report first, then one without the line `broken`; the database and the report directory
    unreachable."""
    (tmp_path / "good.pdf").write_bytes(make_pdf([LINES]))
    (tmp_path / "broken.pdf").write_bytes(make_pdf([[line for line in LINES if line[0] != broken]]))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)  # restored after the test: `main` sets it (F3)
    monkeypatch.setattr(ingest, "read_env_file", dict)
    monkeypatch.setattr(ingest, "require_dev_url", lambda env: "postgresql://unused")
    monkeypatch.setattr(ingest, "documents_dir", lambda env: tmp_path)
    monkeypatch.setattr(ingest, "prose_report_dir", lambda env: tmp_path)
    monkeypatch.setattr(ingest, "load_ingest_settings", lambda: ("tokenizer", "revision", 400))
    monkeypatch.setattr(ingest, "token_counter", lambda name, revision: lambda text: len(text.split()))
    monkeypatch.setattr(ingest, "load_document_rules", lambda: [_meta("good.pdf"), _meta("broken.pdf")])
    monkeypatch.setattr(ingest, "load_marker_exceptions", dict)
    monkeypatch.setattr(ingest.psycopg, "connect", _never)
    monkeypatch.setattr(ingest, "write_hyphen_report", _never)


def test_a_pdf_over_its_cap_stops_ingestion_with_one_line_naming_the_file_and_the_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture
) -> None:
    """Owner, Phase 5 review: no traceback, a non-zero exit, nothing written."""
    _setup(monkeypatch, tmp_path, broken="none of the lines")
    cap = (tmp_path / "good.pdf").stat().st_size - 1
    monkeypatch.setattr(limits, "PDF_MAX_BYTES", cap)

    with caplog.at_level("ERROR", logger="landrelease_llm.prose.ingest"):
        status = ingest.main()

    assert status == 1
    size = (tmp_path / "good.pdf").stat().st_size
    assert [record.getMessage() for record in caplog.records if record.levelname == "ERROR"] == [
        f"refused, nothing written: good.pdf: {size} bytes, over the cap of {cap} bytes"
    ]
    assert all(record.exc_info is None for record in caplog.records)
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("broken", "named"),
    [
        ("2. CONTEXT", "chapters: 1 of 3 found in sequence; missing [2]"),
        ("3. ERADICATION", "items: 2 of 4 found in sequence; missing [3]"),
    ],
)
def test_a_report_missing_a_section_or_an_item_is_refused_before_anything_is_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture, broken: str, named: str
) -> None:
    _setup(monkeypatch, tmp_path, broken)

    with caplog.at_level("ERROR", logger="landrelease_llm.prose.ingest"):
        status = ingest.main()

    assert status != 0
    assert f"broken.pdf: refused, nothing written: {named}" in caplog.text

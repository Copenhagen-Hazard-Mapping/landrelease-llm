# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The size caps on input files (M-09, D12): checked before a reader loads a file, and for XLSX also the archive's
declared uncompressed size before openpyxl opens it.

Synthetic files only. The caps are checked at their real values on sparse files (a file of 2 GB takes no disk space)
and on a deflated archive of zeros (a few hundred kB declaring 500 MB). The readers are checked with the caps
lowered, so a small file stands for a large one.
"""

import hashlib
import json
import zipfile
from collections.abc import Callable
from pathlib import Path

import openpyxl
import pytest

from landrelease_llm import limits
from landrelease_llm.extraction import concepts, corpus, crosswalk, gazetteer, setup
from landrelease_llm.handover import aoav
from landrelease_llm.limits import InputTooLarge
from landrelease_llm.ontology import workbook
from landrelease_llm.prose import reader
from landrelease_llm.retrieval import grade

D12 = [
    ("PDF_MAX_BYTES", 200 * 10**6),
    ("XLSX_MAX_BYTES", 50 * 10**6),
    ("XLSX_MAX_UNCOMPRESSED_BYTES", 500 * 10**6),
    ("GEOJSON_MAX_BYTES", 2 * 10**9),
    ("JSON_MAX_BYTES", 100 * 10**6),
    ("JSONL_MAX_BYTES", 1 * 10**9),
]
BLOCK = b"\0" * 10**6


def _sparse(path: Path, size: int) -> Path:
    with path.open("wb") as handle:
        handle.truncate(size)
    return path


def _zeros_archive(path: Path, size: int) -> Path:
    """An archive with one deflated member of `size` zero bytes: small on disk, large once unpacked."""
    with (
        zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive,
        archive.open("xl/worksheets/sheet1.xml", "w", force_zip64=True) as member,
    ):
        for _ in range(size // len(BLOCK)):
            member.write(BLOCK)
        member.write(b"\0" * (size % len(BLOCK)))
    return path


@pytest.mark.parametrize(("name", "value"), D12)
def test_the_caps_are_the_d12_values(name: str, value: int) -> None:
    assert getattr(limits, name) == value


@pytest.mark.parametrize(
    "name", ["PDF_MAX_BYTES", "XLSX_MAX_BYTES", "GEOJSON_MAX_BYTES", "JSON_MAX_BYTES", "JSONL_MAX_BYTES"]
)
def test_a_file_at_the_cap_passes_and_one_byte_more_is_refused_naming_the_file_and_the_cap(
    tmp_path: Path, name: str
) -> None:
    cap = getattr(limits, name)
    assert limits.refuse_large(_sparse(tmp_path / "at.bin", cap), cap) is None
    with pytest.raises(InputTooLarge) as excinfo:
        limits.refuse_large(_sparse(tmp_path / "above.bin", cap + 1), cap)
    assert str(excinfo.value) == f"above.bin: {cap + 1} bytes, over the cap of {cap} bytes"
    assert str(tmp_path) not in str(excinfo.value)


@pytest.fixture(scope="module")
def archives(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Two small archives declaring exactly the uncompressed cap and one byte more."""
    cap, folder = limits.XLSX_MAX_UNCOMPRESSED_BYTES, tmp_path_factory.mktemp("archives")
    return _zeros_archive(folder / "at.xlsx", cap), _zeros_archive(folder / "above.xlsx", cap + 1)


def test_an_archive_declaring_the_uncompressed_cap_passes_and_one_byte_more_is_refused(
    archives: tuple[Path, Path],
) -> None:
    at, above = archives
    cap = limits.XLSX_MAX_UNCOMPRESSED_BYTES
    assert above.stat().st_size < 10**6  # small on disk
    assert limits.refuse_large_workbook(at) is None
    with pytest.raises(InputTooLarge) as excinfo:
        limits.refuse_large_workbook(above)
    assert str(excinfo.value) == f"above.xlsx: {cap + 1} bytes uncompressed, over the cap of {cap} bytes"


# Every reader checks before it loads


def _workbook(path: Path) -> Path:
    book = openpyxl.Workbook()
    book.active.title = "Sheet"
    book.active.append(["value", "label"])
    book.active.append(["a", "b"])
    book.save(path)
    return path


def _geojson(path: Path) -> Path:
    feature = {"type": "Feature", "properties": {"id": "1", "name": "Synthetic"}, "geometry": None}
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}), encoding="utf-8")
    return path


GAZETTEER_RULES = {"adm1_id_property": "id", "adm2_id_property": "id", "name_property": "name"}
GEOJSON_READERS: list[Callable[[Path], object]] = [
    lambda path: gazetteer.read_units(path, gazetteer.ADM1, {"gazetteer": GAZETTEER_RULES}),
    lambda path: corpus.read_corpus(path, {"corpus": {}}),
]
WORKBOOK_READERS: list[Callable[[Path], object]] = [
    workbook.read_workbook,
    lambda path: crosswalk.read_chm_sheet(path, {"sheet": "Sheet"}),
]


def test_the_pdf_reader_refuses_a_file_over_the_cap_before_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "report.pdf"
    path.write_bytes(b"%PDF-1.7 synthetic, not a real document")
    monkeypatch.setattr(limits, "PDF_MAX_BYTES", path.stat().st_size - 1)
    with pytest.raises(InputTooLarge, match="report.pdf"):
        reader.read_pdf(path)


@pytest.mark.parametrize("read", GEOJSON_READERS)
def test_the_geojson_readers_refuse_a_file_over_the_cap_before_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: Callable[[Path], object]
) -> None:
    path = _geojson(tmp_path / "points.geojson")
    monkeypatch.setattr(limits, "GEOJSON_MAX_BYTES", path.stat().st_size - 1)
    with pytest.raises(InputTooLarge, match="points.geojson"):
        read(path)


@pytest.mark.parametrize("read", WORKBOOK_READERS)
def test_the_workbook_readers_refuse_a_file_over_the_cap_before_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: Callable[[Path], object]
) -> None:
    path = _workbook(tmp_path / "book.xlsx")
    monkeypatch.setattr(limits, "XLSX_MAX_BYTES", path.stat().st_size - 1)
    with pytest.raises(InputTooLarge, match="book.xlsx: .* bytes, over the cap"):
        read(path)


@pytest.mark.parametrize("read", WORKBOOK_READERS)
def test_the_workbook_readers_refuse_an_archive_over_the_uncompressed_cap_before_openpyxl_opens_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: Callable[[Path], object]
) -> None:
    path = _workbook(tmp_path / "book.xlsx")
    monkeypatch.setattr(limits, "XLSX_MAX_UNCOMPRESSED_BYTES", 100)
    monkeypatch.setattr(openpyxl, "load_workbook", lambda *args, **kwargs: pytest.fail("openpyxl opened it"))
    with pytest.raises(InputTooLarge, match="book.xlsx: .* bytes uncompressed, over the cap of 100 bytes"):
        read(path)


# Operator-supplied JSON and JSONL (owner, Phase 5 review, 2026-11-11); not the run directory's own files


JSON_READERS: list[Callable[[Path], object]] = [
    gazetteer.read_district_table,
    crosswalk.read_owner_crosswalk,
    aoav.read_classes,
    concepts.load_concepts_file,
]


@pytest.mark.parametrize("read", JSON_READERS)
def test_the_operator_json_readers_refuse_a_file_over_the_cap_before_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: Callable[[Path], object]
) -> None:
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"classes": {}, "districts": {}}), encoding="utf-8")
    monkeypatch.setattr(limits, "JSON_MAX_BYTES", path.stat().st_size - 1)
    with pytest.raises(InputTooLarge, match="table.json"):
        read(path)


def test_the_evaluation_questions_reader_refuses_a_file_over_the_jsonl_cap_before_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text(json.dumps({"question": "What is cancellation?", "lang": "en"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(limits, "JSONL_MAX_BYTES", path.stat().st_size - 1)
    with pytest.raises(InputTooLarge, match="questions.jsonl"):
        grade.load_questions(path)


def test_the_handover_corpus_reader_refuses_a_file_over_the_geojson_cap_before_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _geojson(tmp_path / "points.geojson")
    monkeypatch.setattr(limits, "GEOJSON_MAX_BYTES", path.stat().st_size - 1)
    with pytest.raises(InputTooLarge, match="points.geojson"):
        aoav._read_corpus(path)


# Hashing: the cap first, then in chunks


@pytest.mark.parametrize("size", [0, 1, 3 * 2**20 + 17])
def test_the_chunked_hash_is_the_digest_of_the_whole_file(tmp_path: Path, size: int) -> None:
    path = tmp_path / "input.bin"
    path.write_bytes(bytes(range(256)) * (size // 256) + bytes(size % 256))
    assert setup.sha256_file(path, size) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_hash_checks_the_cap_before_it_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _sparse(tmp_path / "huge.geojson", limits.GEOJSON_MAX_BYTES + 1)
    monkeypatch.setattr(hashlib, "file_digest", lambda *args: pytest.fail("hashed before the cap"))
    with pytest.raises(InputTooLarge, match="huge.geojson"):
        setup.sha256_file(path, limits.GEOJSON_MAX_BYTES)


def _run_inputs(tmp_path: Path) -> setup.RunInputs:
    (tmp_path / "ontology").mkdir()
    _workbook(tmp_path / "ontology" / "book.xlsx")
    for name in ("concepts.json", "crosswalk.json", "districts.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    for name in ("corpus.geojson", "adm1.geojson", "adm2.geojson"):
        _geojson(tmp_path / name)
    names = ("concepts.json", "crosswalk.json", "corpus.geojson", "adm1.geojson", "adm2.geojson", "districts.json")
    return setup.RunInputs(tmp_path / "ontology", *(tmp_path / name for name in names), tmp_path / "out")


@pytest.mark.parametrize(
    ("cap", "named"),
    [
        ("JSON_MAX_BYTES", "districts.json"),
        ("GEOJSON_MAX_BYTES", "corpus.geojson"),
        ("XLSX_MAX_BYTES", "book.xlsx"),
    ],
)
def test_every_input_hash_checks_the_cap_of_its_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cap: str, named: str
) -> None:
    inputs = _run_inputs(tmp_path)
    kinds = {"corpus", "workbooks", "adm1", "adm2", "districts", "crosswalk", "concepts"}
    assert set(setup.input_hashes(inputs)) == kinds
    monkeypatch.setattr(limits, cap, 1)
    with pytest.raises(InputTooLarge, match=named):
        setup.input_hashes(inputs)

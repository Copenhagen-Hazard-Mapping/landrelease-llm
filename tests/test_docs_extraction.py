# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""`docs/extraction.md` (P5b, Gate 1 package E; VX.81, VX.95, VX.97): public-safe, in the outline's order, the run
times only as measured with their hardware, and linked from the README.

Whether it holds an ontology label, corpus text or the content of CHM's files is the owner's reading; the ontology's
ID patterns are scanned here, with the patterns of `test_repository_rules.py`.
"""

import re
from pathlib import Path

from test_repository_rules import INTERIM_ID, STABLE_ID

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "extraction.md"
README = REPO / "README.md"
SECTIONS = [
    "Contents",
    "Ingesting a dataset",
    "Inputs by role",
    "Outputs",
    "Scoring",
    "The figures",
    "The database",
    "The app",
    "Reproducibility",
]
HARDWARE = "MacBook Pro (MacBookPro18,2), Apple M1 Max, 10 cores, 64 GB"


def _text() -> str:
    return DOC.read_text(encoding="utf-8")


def _anchor(heading: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", heading.lower()).replace(" ", "-")


def test_the_document_holds_no_ontology_id() -> None:
    text = _text()
    assert STABLE_ID.findall(text) == []
    assert INTERIM_ID.findall(text) == []


def test_it_starts_with_ingesting_a_dataset_then_follows_the_outline() -> None:
    assert re.findall(r"^## (.+)$", _text(), flags=re.MULTILINE) == SECTIONS


def test_the_run_time_is_given_as_measured_with_its_hardware_and_the_others_as_not_measured() -> None:
    rows = {line.split("|")[1].strip(): line for line in _text().splitlines() if line.startswith("| `")}
    # 6b (owner, 2026-11-11): the real corpus's record count and times are placeholders
    assert "`<h>` h `<min>` min for `<N>` records, `<s>` s per record" in rows["`run --all`"]
    assert HARDWARE in rows["`run --all`"]
    for command in ("`evaluate`", "`check`", "`load`"):
        assert "| not measured |" in rows[command]


def test_the_ingesting_section_states_the_fields_required_and_another_sources_reader() -> None:
    section = _text().split("## Ingesting a dataset", 1)[1].split("\n## ", 1)[0]
    assert "A dataset must have the AOAV corpus's fields today" in section
    assert "Another source needs its own reader" in section and "OCR" in section
    for command in ("check", "run --code-revision", "evaluate --code-revision", "load RUN_DIR", "ingest", "--resume"):
        assert command in section


def test_its_links_resolve_to_files_and_headings() -> None:
    text = _text()
    readme = README.read_text(encoding="utf-8")
    headings = {_anchor(h) for h in re.findall(r"^#{2,3} (.+)$", text, flags=re.MULTILINE)}
    readme_headings = {_anchor(h) for h in re.findall(r"^#{2,3} (.+)$", readme, flags=re.MULTILINE)}
    for target in re.findall(r"\]\(([^)]+)\)", text):
        path, _, anchor = target.partition("#")
        if not path:
            assert anchor in headings, target
            continue
        assert (DOC.parent / path).resolve() == README, target
        assert anchor in readme_headings, target


def test_the_readme_points_to_it() -> None:
    readme = README.read_text(encoding="utf-8")
    assert "[docs/extraction.md](docs/extraction.md)" in readme
    assert "- [Record extraction](#record-extraction)" in readme


def test_no_shipped_document_names_the_local_specs() -> None:
    assert "specs/" not in _text()


def test_it_and_the_provenance_state_the_aoav_terms_and_internal_use() -> None:
    provenance = (REPO / "PROVENANCE.md").read_text(encoding="utf-8")
    for text in (" ".join(_text().split()), " ".join(provenance.split())):
        assert '"Source: Action on Armed Violence (AOAV), explosive violence data"' in text
        # CHM item 10 (2026-11-16): AOAV publishes under CC BY and is credited; sharing the outputs is still open.
        assert "AOAV publishes the data under a Creative Commons Attribution licence (CC BY)" in text
        assert "is credited as the source with the attribution above" in text
        assert "to be confirmed by CHM" not in text
        assert "internal use only" in text
        assert "The repository holds no AOAV record and no rule derived from the records" in text
        assert "in the private rules folder (`PRIVATE_RULES_DIR`)" in text
        assert "town centroids, never incident locations" in text

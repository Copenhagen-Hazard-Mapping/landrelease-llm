# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The repository's publication files (M-15, M-19, D13): licence headers on the files that can carry a comment, the
ignore patterns for keys and generated outputs, and `SECURITY.md`.

Reads tracked files only; no data.
"""

import fnmatch
import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
COPYRIGHT = "Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH"
SPDX = "SPDX-License-Identifier: Apache-2.0"

#: Every non-Python file that can carry a comment and was without the header (6c); JSON files cannot. Not
#: `db/rag_schema.sql`: revision 0001 pins its SHA-256 (`migrations/versions/0001_baseline.py`), so it stays unchanged.
HEADED = {
    ".streamlit/config.toml": "#",
    "alembic.ini": "#",
    "pyproject.toml": "#",
    "docker/testdb/Dockerfile": "#",
    "docker/testdb/initdb/01-schemas.sql": "--",
    "db/smoke_test.sql": "--",
    "db/migrations/002_multilingual.sql": "--",
}
#: The ignore patterns of 6d: keys, the shell's environment file, and the generated JSONL and GeoJSON outputs by name.
IGNORED = ["*.pem", "*.key", ".envrc", "replies.jsonl", "evidence.jsonl", "aoav_*.geojson", "*.geojson.partial"]
SKIPPED_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "specs"}


@pytest.mark.parametrize(("name", "comment"), sorted(HEADED.items()))
def test_each_file_starts_with_the_copyright_and_licence_header(name: str, comment: str) -> None:
    lines = (REPO / name).read_text(encoding="utf-8").splitlines()
    assert lines[:2] == [f"{comment} {COPYRIGHT}", f"{comment} {SPDX}"]


def test_the_ignore_file_holds_the_patterns_for_keys_and_generated_outputs() -> None:
    lines = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert [pattern for pattern in IGNORED if pattern not in lines] == []


def test_no_file_in_the_working_tree_matches_the_new_patterns() -> None:
    """The patterns ignore no fixture: no file outside the skipped folders matches one."""
    matched = []
    for folder, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in SKIPPED_DIRS and not d.endswith(".egg-info")]
        matched += [name for name in files if any(fnmatch.fnmatch(name, pattern) for pattern in IGNORED)]
    assert matched == []


def test_the_security_policy_states_how_to_report_the_assumptions_and_the_limitations() -> None:
    text = (REPO / "SECURITY.md").read_text(encoding="utf-8")
    for heading in ("## Reporting a vulnerability", "## Operating assumptions", "## Known limitations"):
        assert heading in text
    assert "private vulnerability reporting" in text


def test_the_readme_links_the_security_policy() -> None:
    assert "[`SECURITY.md`](SECURITY.md)" in (REPO / "README.md").read_text(encoding="utf-8")


#: CHM item 9 (2026-11-16): reports go privately to both maintainers through the Security tab; no person, no address.
REPORTING = (
    "Report a suspected vulnerability privately to the maintainers at Copenhagen Hazard Mapping and GeoLambda GmbH, "
    "through GitHub's private vulnerability reporting: on the repository page, open the **Security** tab and choose "
    "**Report a vulnerability**. Do not use public issues, pull requests or discussions for vulnerabilities."
)
MAIL_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")


def test_the_security_policy_sends_reports_to_both_maintainers_through_the_security_tab() -> None:
    text = (REPO / "SECURITY.md").read_text(encoding="utf-8")
    assert REPORTING in " ".join(text.split())
    assert not MAIL_ADDRESS.search(text)


def test_the_readme_sends_reports_to_the_maintainers_through_the_security_tab() -> None:
    readme = " ".join((REPO / "README.md").read_text(encoding="utf-8").split())
    assert "privately, to the maintainers, through the repository's **Security** tab" in readme


def test_the_citation_version_is_the_package_version() -> None:
    """Both change together at release (owner); nothing else pins them equal."""
    citation = re.search(r"^version: (\S+)$", (REPO / "CITATION.cff").read_text(encoding="utf-8"), re.MULTILINE)
    package = re.search(r'^version = "([^"]+)"$', (REPO / "pyproject.toml").read_text(encoding="utf-8"), re.MULTILINE)
    assert citation and package and citation.group(1) == package.group(1)


def test_the_readme_starts_the_container_with_an_env_file_never_a_password_on_the_command_line() -> None:
    """M-16 (Phase 8): a password given with `-e` stays in the shell history and in `ps`."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    run = readme.split("docker run -d", 1)[1].split("```", 1)[0]
    assert "--env-file " in run
    assert "POSTGRES_PASSWORD" not in run and "POSTGRES_USER" not in run


def test_the_test_image_pins_its_base_by_digest_and_pg_textsearch_by_commit() -> None:
    """M-16 (Phase 8): a tag can move, a digest and a commit cannot; the build fails if the clone is another commit."""
    text = (REPO / "docker/testdb/Dockerfile").read_text(encoding="utf-8")
    froms = re.findall(r"^FROM .*$", text, re.MULTILINE)
    assert froms and all(re.fullmatch(r"FROM postgis/postgis:18-3\.6@sha256:[0-9a-f]{64}", line) for line in froms)
    assert re.search(r"^ARG PGTS_COMMIT=[0-9a-f]{40}$", text, re.MULTILINE)
    assert 'git -C /tmp/pgts checkout --detach "${PGTS_COMMIT}"' in text
    assert 'test "$(git -C /tmp/pgts rev-parse HEAD)" = "${PGTS_COMMIT}"' in text


def test_the_citation_names_the_repository_by_its_address() -> None:
    """The repository keeps its address when it goes public (owner, 2026-11-18)."""
    text = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    assert 'repository-code: "https://github.com/Copenhagen-Hazard-Mapping/landrelease-llm"\n' in text

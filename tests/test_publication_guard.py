# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The publication guard (M-14; owner, 2026-11-11): what must never reach a clone of this repository.

Ported from landrelease's guards, read from the files, no import of the code:

- no absolute home path;
- no reference to the commercial agreement, the word itself in any sense (`LICENSE` is exempt);
- no term from the file `LANDRELEASE_GUARD_TERMS` names, the place names of the corpus region;
- no person name from the reviewed names file `MASK_NAMES_FILE` names;
- no Arabic-script line outside the allowlist of the synthetic strings from the review's inventory.

Terms and names match as landrelease's place-name guard matches them (6.0): case-insensitive, a run of spaces,
hyphens or underscores allowed inside a term, and only at letter boundaries: no letter directly before or after,
except that a lower-to-upper case change is a boundary; underscores, digits and punctuation separate words; letters
are Unicode letters. The terms and names are never written here and never reported: a hit names its file, line and
kind. The terms and names guards each skip when their file is not available, as in landrelease; both variables are
read from the process environment only, since no test reads the developer's `.env` (conftest).

The scan reads the tracked roots below and the top-level files; never `.env`, `specs/`, an ignored data folder or a
cache. Every top-level entry is either read or excluded by name, so a new folder cannot escape the guard unnoticed.
Lines carrying `publication-guard-pattern` are this module's own patterns and are exempt.

Known items, not guarded here (owner, 2026-11-11): AOAV's column names and three of its category labels in the tests
and the docs are open, depending on CHM's decision; replacing them with invented names is a release step if CHM does
not allow them in public (6b decision). The three place names replaced in 6e are now guard terms (91 in all).
"""

import functools
import hashlib
import os
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GUARD_EXEMPT = "publication-guard-pattern"
TERMS_KEY = "LANDRELEASE_GUARD_TERMS"
NAMES_KEY = "MASK_NAMES_FILE"
VARIANT_SEPARATOR = " | "

#: The tracked folders and the top-level files the scan reads; nothing else.
SCAN_ROOTS = ("src", "tests", "scripts", "docs", "migrations", "db", "docker", "private_rules.example", ".streamlit")
#: Never read, wherever they appear: caches and build output.
SKIPPED_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache"}
#: Top-level files never read: the developer's settings and the operating system's folder state.
SKIPPED_TOP = {".env", ".DS_Store"}
#: Top-level folders never read: version control, the environment, local working material and data (git-ignored),
#: and caches; `*.egg-info` too. With `SCAN_ROOTS` they must name every top-level folder (completeness test).
EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "specs",
        "data",
        "models",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        ".ipynb_checkpoints",
        ".idea",
        ".vscode",
    }
)

HOME_PATH = re.compile(  # publication-guard-pattern
    r"/Users/|/home/[a-z]|[A-Za-z]:\\\\Users\\\\"  # publication-guard-pattern
    r"|~/(?:Downloads|Documents|Desktop|Library)"  # publication-guard-pattern
)
AGREEMENT = re.compile(r"contract", re.IGNORECASE)  # publication-guard-pattern
AGREEMENT_EXEMPT = frozenset({"LICENSE"})
ARABIC_SCRIPT = re.compile("[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]")
SEPARATORS = str.maketrans("", "", " -_")

#: SHA-256 of each Arabic-script line (stripped) per file: the synthetic strings of the review's inventory, plus the
#: one synthetic answer line `tests/test_ui_app.py` gained in Phase 4 (M-02). The text is not repeated here.
ARABIC_ALLOWLIST: dict[str, frozenset[str]] = {
    "db/smoke_test.sql": frozenset(
        {
            "108679aa90e267425f83db625569bdf502985c8e8ff1db6b842c0fe0cf6727bf",
            "2310cd92ae146e2dfe9e05113184b010afb010161325bc9ecb1e2761a174004e",
            "beab887e53c55cb6ab13a6b0ffc2d92bc7c4bd612cfa3b5641bfbc8afbc52090",
        }
    ),
    "src/landrelease_llm/answer/prompt.py": frozenset(
        {
            "5789924cd69653680037b1c736e6e8af9c1abaed0dba1a012b3421000c3016ef",
            "d35ea9fa85173e24f0c7939f8800e9cf1d98bf1ff98b64d994b9cc504477cae3",
            "f917f37fe844d41df0ed7a9f90bf70877e20416d60005c9a9f98cddcebb96afb",
        }
    ),
    "src/landrelease_llm/answer/rules/answer.json": frozenset(
        {
            "2caf97549d51638df5589313349d81f2f3f100a101549635c70cb67b151b402c",
        }
    ),
    "tests/test_answer_answer.py": frozenset(
        {
            "108aae055f36afc6e49d7c42a997dc4c6bc65e39c4c74b7b8815e8eb7fdec1bf",
            "31f9fdcac03fa5745c387876c1348827471386a7c726b06b2a40ab7c4b8bac78",
            "dab50935cb0bb05a44be1637b9d0bea21014651196071ceb12dc40d7f0593c44",
        }
    ),
    "tests/test_answer_prompt.py": frozenset(
        {
            "108aae055f36afc6e49d7c42a997dc4c6bc65e39c4c74b7b8815e8eb7fdec1bf",
            "2eb2e942705f66c44a4d340fbadc4e258a5b633ef0a0db1a79348219648bef2b",
            "e4c566294aef48c51c145fc935d19b606b05c490fa873b046f8a1927b5e9993f",
            "f01910e85bf72b3b110d47edb7af4721d13151d52e7ca81e93ab258d7b4055db",
        }
    ),
    "tests/test_migrations.py": frozenset(
        {
            "1870398ba7df992e0194f877f1781fb0ff8c1429847e0630be3c7d90acab86db",
            "a79e5d0ba7c9855655c5feca7106b280ff6da1b1e346b67c3550cc1f075387ed",
            "b57ee99beef651a5dbaa94c169f0971712d02da6bb8f89c57ffc63b2f01464b9",
            "d3c71c2340aa5efc1c5dbfe69cd80b0d47f4c1b6715a2f25630382c787b3ec20",
        }
    ),
    "tests/test_retrieval_search.py": frozenset(
        {
            "06ae608070e6122d5f30e4273d6fec978643983e7011774f49a4deb5bd810c4c",
            "684a50a1991b12ba8955aea03dfd2013e369b102704d595c7c9414bb67bc4a31",
            "70fb6b7fc03ca0212a7f30a9c5efeb9a2342eead05588d09b04155ea74510bf8",
        }
    ),
    "tests/test_ui_app.py": frozenset(
        {
            "2f1cbb4cfed5e7ff687f617f5c81d1684da1a84c696c2b6e4a22d978d4496343",
            "3894ff1fef27318ee17e0412e9269eefb27517d990434611bfbb7d2e3662a2ca",
            "9dde45ff52393a4aaf1f02623b5503bfd5b0afcd8b307fa4490ef11023ca28bb",
            "e80ce22b92f307971e911ea432f8491ce18116284c5ad013e58a29ac1898d5e5",
            "f655c32aa5a90a1d01510efa6ce3f3aeddc629245b6db5496dd826b97835f932",
            "f955e4cc5fdfbc57004d9f79e8d42cc328f5a7032dd477ce960708523feb4d99",
        }
    ),
}


def _is_text(path: Path) -> bool:
    try:
        return b"\x00" not in path.read_bytes()[:4096]
    except OSError:
        return False


def _is_ignored_top(name: str) -> bool:
    return name in SKIPPED_TOP or (name.startswith(".env.") and name != ".env.example")


def scan_files() -> list[Path]:
    """The files the guard reads, refusing an empty set: a guard that reads nothing passes."""
    files = [p for p in sorted(REPO.iterdir()) if p.is_file() and not _is_ignored_top(p.name) and _is_text(p)]
    for root in (REPO / name for name in SCAN_ROOTS):
        for path in sorted(root.rglob("*")) if root.is_dir() else []:
            parts = set(path.relative_to(REPO).parts)
            if path.is_file() and not parts & SKIPPED_PARTS and not any(p.endswith(".egg-info") for p in parts):
                files += [path] if _is_text(path) else []
    assert files, f"the guard resolved no files under {REPO}"
    return files


def unlisted_top_entries() -> list[str]:
    """Top-level entries the guard neither reads nor excludes by name: a new folder, or a file it cannot read."""
    read = set(scan_files())
    return [
        path.name
        for path in sorted(REPO.iterdir())
        if path not in read
        and path.name not in SCAN_ROOTS
        and path.name not in EXCLUDED_DIRS
        and not path.name.endswith(".egg-info")
        and not _is_ignored_top(path.name)
    ]


def _lines(path: Path) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [(number, line) for number, line in enumerate(text.splitlines(), 1) if GUARD_EXEMPT not in line]


def _where(path: Path, number: int, kind: str) -> str:
    return f"{path.relative_to(REPO)}:{number}: {kind}"


@functools.cache
def _term_pattern(term: str) -> re.Pattern[str]:
    letters = term.translate(SEPARATORS)
    return re.compile("(?=(" + "[ _-]*".join(map(re.escape, letters)) + "))", re.IGNORECASE)


def _at_boundaries(line: str, start: int, end: int) -> bool:
    before = line[start - 1] if start else ""
    after = line[end] if end < len(line) else ""
    opens = not before.isalpha() or (before.islower() and line[start].isupper())
    closes = not after.isalpha() or (line[end - 1].islower() and after.isupper())
    return opens and closes


def has_term(line: str, term: str) -> bool:
    """`term` in `line` at letter boundaries (6.0)."""
    matches = _term_pattern(term).finditer(line)
    return any(_at_boundaries(line, m.start(1), m.end(1)) for m in matches if m.group(1))


def _listed_file(key: str) -> Path:
    """The file the process environment names under `key`; the calling test skips without it."""
    name = os.environ.get(key)
    if not name or not Path(name).is_file():
        pytest.skip(f"{key} is not set or names no file: that guard is not available here")
    return Path(name)


def guard_terms() -> list[str]:
    lines = (line.strip() for line in _listed_file(TERMS_KEY).read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def mask_names() -> list[str]:
    lines = (line.strip() for line in _listed_file(NAMES_KEY).read_text(encoding="utf-8").splitlines())
    names = (
        name.strip() for line in lines if line and not line.startswith("#") for name in line.split(VARIANT_SEPARATOR)
    )
    return sorted({name for name in names if name})


def hits(terms: list[str], kind: str) -> list[str]:
    """Every line holding one of `terms`, by file, line and `kind`, never the term."""
    return [
        _where(path, number, kind)
        for path in scan_files()
        for number, line in _lines(path)
        if any(has_term(line, term) for term in terms)
    ]


def pattern_hits(pattern: re.Pattern[str], kind: str, exempt: frozenset[str] = frozenset()) -> list[str]:
    return [
        _where(path, number, kind)
        for path in scan_files()
        if path.name not in exempt
        for number, line in _lines(path)
        if pattern.search(line)
    ]


def arabic_lines() -> dict[str, list[tuple[int, str]]]:
    """Each file's Arabic-script lines: their number and the SHA-256 of the stripped line."""
    found: dict[str, list[tuple[int, str]]] = {}
    for path in scan_files():
        for number, line in _lines(path):
            if ARABIC_SCRIPT.search(line):
                digest = hashlib.sha256(line.strip().encode("utf-8")).hexdigest()
                found.setdefault(path.relative_to(REPO).as_posix(), []).append((number, digest))
    return found


def arabic_hits() -> list[str]:
    return [
        f"{name}:{number}: Arabic-script line not in the allowlist"
        for name, lines in arabic_lines().items()
        for number, digest in lines
        if digest not in ARABIC_ALLOWLIST.get(name, frozenset())
    ]


# The guards over the repository


def test_no_absolute_home_path_is_committed() -> None:
    assert pattern_hits(HOME_PATH, "home path") == []


def test_no_contract_reference_is_committed() -> None:  # publication-guard-pattern
    assert pattern_hits(AGREEMENT, "agreement reference", AGREEMENT_EXEMPT) == []


def test_no_guard_term_is_committed() -> None:
    assert hits(guard_terms(), "guard term") == []


def test_no_name_from_the_names_file_is_committed() -> None:
    assert hits(mask_names(), "person name") == []


def test_every_arabic_script_line_is_an_allowlisted_synthetic_string() -> None:
    assert arabic_hits() == []


def test_every_top_level_entry_is_read_or_excluded_by_name() -> None:
    """A new top-level folder, or a top-level file the guard cannot read, fails here instead of escaping the guard."""
    assert unlisted_top_entries() == []


def test_a_new_top_level_folder_or_an_unreadable_file_is_reported_and_an_excluded_one_is_not(checkout: Path) -> None:
    _plant(checkout, "newfolder/notes.md", "x\n")
    _plant(checkout, "specs/notes.md", "x\n")
    _plant(checkout, ".env", "x\n")
    (checkout / "logo.png").write_bytes(b"\x89PNG\x00")
    assert unlisted_top_entries() == ["logo.png", "newfolder"]


# Proof tests: an invented term and an invented name, in a throwaway checkout


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    terms, names = tmp_path / "terms.txt", tmp_path / "names.txt"
    terms.write_text("# invented for the test\n\nZorbaville\n", encoding="utf-8")
    names.write_text("# invented\nQuillon Varr | Quillon\n", encoding="utf-8")
    monkeypatch.setenv(TERMS_KEY, str(terms))
    monkeypatch.setenv(NAMES_KEY, str(names))
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "clean.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "REPO", repo)
    return repo


def _plant(repo: Path, relative: str, text: str) -> None:
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    "relative", ["src/notes.py", "tests/t.py", "docs/guide.md", "README.md", ".streamlit/config.toml", "db/x.sql"]
)
def test_a_planted_term_is_caught_by_file_line_and_kind_only(checkout: Path, relative: str) -> None:
    _plant(checkout, relative, "a = 1\nSOURCE = 'NOTES_zorba-ville_B4.docx'\n")
    assert hits(guard_terms(), "guard term") == [f"{relative}:2: guard term"]


def test_a_planted_name_or_one_of_its_variants_is_caught(checkout: Path) -> None:
    _plant(checkout, "tests/t.py", "text = 'quillon said so'\nother = 'Quillonish'\n")
    assert hits(mask_names(), "person name") == ["tests/t.py:1: person name"]


@pytest.mark.parametrize(
    ("line", "hit"),
    [
        ("Teams travelled north.", False),  # inside an ordinary word
        ("vell_north = 1", True),  # snake_case
        ("survey_Vell_2024.csv", True),  # a file name
        ("loadVellData()", True),  # camelCase
        ("vell-ville", True),
        ("\u00e9vell", False),  # a Unicode letter directly before
        ("vell\u00e9", False),
    ],
)
def test_terms_match_only_at_letter_boundaries_as_in_landrelease(line: str, hit: bool) -> None:
    assert has_term(line, "Vell") is hit


@pytest.mark.parametrize(
    "relative", ["specs/notes.md", "data/raw.txt", ".env", "src/x.egg-info/PKG-INFO", "tests/__pycache__/t.txt"]
)
def test_a_folder_or_file_outside_the_scan_list_is_never_read(checkout: Path, relative: str) -> None:
    _plant(checkout, relative, "Zorbaville\n")
    assert hits(guard_terms(), "guard term") == []
    assert checkout / relative not in scan_files()


def test_the_terms_and_names_guards_skip_without_their_files(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key, read in ((TERMS_KEY, guard_terms), (NAMES_KEY, mask_names)):
        monkeypatch.delenv(key)
        with pytest.raises(pytest.skip.Exception, match=key):
            read()


def test_the_home_path_and_agreement_patterns_catch_what_they_must(checkout: Path) -> None:
    _plant(checkout, "docs/a.md", "see /" + "Users/someone/x\n")
    _plant(checkout, "docs/b.md", "the con" + "tract says\n")
    _plant(checkout, "LICENSE", "con" + "tract\n")
    assert pattern_hits(HOME_PATH, "home path") == ["docs/a.md:1: home path"]
    assert pattern_hits(AGREEMENT, "agreement reference", AGREEMENT_EXEMPT) == ["docs/b.md:1: agreement reference"]


def test_an_arabic_line_outside_the_allowlist_is_caught_and_an_allowlisted_one_passes(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed, other = "\u0645\u0631\u062d\u0628\u0627", "\u0634\u0643\u0631\u0627"
    _plant(checkout, "tests/t.py", f"a = '{allowed}'\nb = '{other}'\n")
    digest = hashlib.sha256(f"a = '{allowed}'".encode()).hexdigest()
    monkeypatch.setattr(sys.modules[__name__], "ARABIC_ALLOWLIST", {"tests/t.py": frozenset({digest})})
    assert arabic_hits() == ["tests/t.py:2: Arabic-script line not in the allowlist"]

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The README after packages C, D and F (P5b, Gate 1 package E2; VX.104 to VX.108): no ontology ID, a layout that
names existing paths, the local model's refusals as the code writes them, the data policy's functions, the links into
`docs/extraction.md`, and the pilot sentence there.

No network, no model: the refusals come from the client with `httpx.MockTransport`.
"""

import re
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from test_repository_rules import INTERIM_ID, STABLE_ID

from landrelease_llm.answer import answer, models
from landrelease_llm.answer.llm import ChatError
from landrelease_llm.answer.ollama import OllamaAnswerModel, ollama_settings
from landrelease_llm.answer.prompt import load_answer_rules
from landrelease_llm.extraction.client import load_extraction_rules

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
DOC = REPO / "docs" / "extraction.md"
LOCAL = load_answer_rules()["models"]["gemma-local"]
OTHER_DIGEST = "ffffffffffff" + "0" * 52


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _flat(text: str) -> str:
    """White space collapsed, so a message wrapped across lines is found."""
    return " ".join(text.split())


def _section(text: str, heading: str) -> str:
    return text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]


def _anchor(heading: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", heading.lower()).replace(" ", "-")


def test_the_readme_holds_no_ontology_id() -> None:
    text = _readme()
    assert STABLE_ID.findall(text) == []
    assert INTERIM_ID.findall(text) == []


def _layout_paths() -> list[str]:
    """The paths of the layout block: a top-level entry, or a child (two spaces) of the last top-level directory."""
    block = _section(_readme(), "Repository layout").split("```", 2)[1]
    paths, parent = [], ""
    for line in block.splitlines()[1:]:
        indent = len(line) - len(line.lstrip(" "))
        if not line.strip() or indent > 2:  # a description's continuation
            continue
        name = line.split()[0]
        path = name if indent == 0 else parent + name
        if indent == 0 and name.endswith("/"):
            parent = name
        paths.append(path)
    return paths


def test_every_path_in_the_layout_exists() -> None:
    paths = _layout_paths()
    for expected in ("src/landrelease_llm/extraction/", "src/landrelease_llm/ui/entry.py", "scripts/run_app.sh"):
        assert expected in paths
    for path in paths:
        assert list(REPO.glob(path.rstrip("/"))), path


def _refusal(*handlers: Callable[[httpx.Request], httpx.Response]) -> str:
    queue = list(handlers)
    transport = httpx.MockTransport(lambda request: queue.pop(0)(request))
    with pytest.raises(ChatError) as caught:
        OllamaAnswerModel(ollama_settings(LOCAL), transport=transport).identify()
    return f"{LOCAL['label']} is not available: {caught.value}"


def _refused_connection(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("synthetic", request=request)


def _tags(models: list[dict[str, str]]) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(200, json={"models": models})


def test_the_local_models_refusals_are_in_troubleshooting_as_the_code_writes_them() -> None:
    section = _flat(_section(_readme(), "Troubleshooting"))
    unreachable = _refusal(_refused_connection, _refused_connection)
    missing = _refusal(_tags([]))
    other = _refusal(_tags([{"name": LOCAL["name"], "digest": OTHER_DIGEST}]))
    assert f"**`{unreachable}`**" in section
    assert f"**`{missing}`**" in section
    assert f"**`{other.replace(OTHER_DIGEST[:12], '<digest>')}`**" in section
    assert "ollama cp <that name> gemma4-26b:q4km" in section
    assert "ollama pull gemma" not in section  # no pull command as the fix (owner, 2026-10-16)


def test_the_data_policys_functions_exist_under_their_names() -> None:
    section = _section(_readme(), "Data policy")
    for module, name in (
        (models, "model_choices"),
        (answer, "prepare_with"),
        (answer, "sendable_sensitivity"),
        (answer, "check_sendable"),
    ):
        assert f"`{name}`" in section
        assert callable(getattr(module, name))
    rules = load_answer_rules()["models"]
    assert {key: entry["sensitivity"] for key, entry in rules.items()} == {"gemma-local": ["public", "internal"]}


def test_the_readmes_links_into_the_extraction_document_resolve() -> None:
    headings = {_anchor(h) for h in re.findall(r"^#{2,3} (.+)$", DOC.read_text(encoding="utf-8"), flags=re.MULTILINE)}
    links = re.findall(r"\]\(docs/extraction\.md(#[^)]*)?\)", _readme())
    assert len(links) >= 3
    for anchor in links:
        assert not anchor or anchor[1:] in headings, anchor


def test_the_pilot_sentence_names_the_rules_files_passes_and_the_option_for_fewer() -> None:
    text = _flat(DOC.read_text(encoding="utf-8"))
    assert "These three passes are the default, from the rules file (`pilot.passes`)" in text
    assert "`--passes` runs fewer, for example `--passes off-1 off-2`" in text
    passes = load_extraction_rules()["pilot"]["passes"]
    assert [(entry["name"], entry["think"]) for entry in passes] == [("off-1", False), ("off-2", False), ("on", True)]


# Personal data (release addition, 2026-11-13): one section in the README, linked from SECURITY.md; every table,
# setting and file it names exists, and every table the code writes is either named there or known to hold no text.

SECURITY = REPO / "SECURITY.md"
SCHEMA_FILES = [REPO / "db" / "rag_schema.sql", *sorted((REPO / "migrations" / "versions").glob("*.py"))]
TABLE = re.compile(r"`((?:rag|extraction|ontology)\.[a-z_]+)`")  # in backticks; `extraction.csv` is a file
FILE_SUFFIXES = (".csv", ".json", ".jsonl")
SETTING = re.compile(r"\b([A-Z][A-Z0-9_]*_(?:DIR|FILE))\b")
#: Tables the code writes that hold no text from a document, a record or a question: ontology and vocabulary rows,
#: concept tags, retrieval scores and grades.
NO_PERSONAL_TEXT = {
    "ontology.concept",
    "ontology.concept_label",
    "rag.concept_role",
    "rag.chunk_concept",
    "rag.retrieval_run",
    "rag.retrieval_result",
    "rag.eval_judgment",
    "extraction.current",
}


def _created_tables() -> set[str]:
    text = "\n".join(path.read_text(encoding="utf-8") for path in SCHEMA_FILES)
    return set(re.findall(r"CREATE TABLE ((?:rag|extraction|ontology)\.[a-z_]+)", text))


def _written_tables() -> set[str]:
    text = "\n".join(path.read_text(encoding="utf-8") for path in (REPO / "src").rglob("*.py"))
    return set(re.findall(r"(?:INSERT INTO|UPDATE) ((?:rag|extraction|ontology)\.[a-z_]+)", text))


def test_the_personal_data_section_is_in_the_contents_and_security_links_to_it() -> None:
    readme = _readme()
    assert "- [Personal data](#personal-data)" in readme
    assert "\n## Personal data\n" in readme
    assert "README.md#personal-data" in SECURITY.read_text(encoding="utf-8")


def test_the_personal_data_section_names_only_tables_and_settings_that_exist() -> None:
    section = _section(_readme(), "Personal data")
    named = {name for name in TABLE.findall(section) if not name.endswith(FILE_SUFFIXES)}
    assert named and named <= _created_tables(), sorted(named - _created_tables())
    settings = set(SETTING.findall(section))
    example = (REPO / ".env.example").read_text(encoding="utf-8")
    assert settings and all(re.search(rf"^#? ?{key}=", example, flags=re.MULTILINE) for key in settings)


def test_every_table_the_code_writes_is_named_in_the_personal_data_section_or_holds_no_text() -> None:
    named = set(TABLE.findall(_section(_readme(), "Personal data")))
    written = _written_tables()
    assert written, "no INSERT or UPDATE found in src/"
    assert written - NO_PERSONAL_TEXT <= named, sorted(written - NO_PERSONAL_TEXT - named)


def test_the_personal_data_section_names_the_masking_and_its_limits_and_makes_no_legal_claim() -> None:
    section = _flat(_section(_readme(), "Personal data"))
    for phrase in ("`MASK_NAMES_FILE`", "can miss names", "`[PERSON-1]`", "only documents marked `public`"):
        assert phrase in section, phrase
    for claim in ("GDPR", "compliant", "compliance", "lawful", "legal advice"):
        assert claim.lower() not in section.lower(), claim

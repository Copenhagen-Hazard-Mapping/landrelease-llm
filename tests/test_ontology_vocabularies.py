# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The owner's vocabularies (event class, outcome, document type) and the concept roles.

Provisional until CHM confirms the event modelling. Tests without a database read the committed
file; `db` tests write into the test database at revision 0003.
"""

import hashlib
from importlib import resources

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from landrelease_llm.ontology.importer import import_ontology
from landrelease_llm.ontology.vocabularies import build_vocabularies, import_roles, load_vocabularies

LANG = "en"


def test_the_committed_vocabularies_hold_the_owners_values_and_roles() -> None:
    data, _, _ = load_vocabularies()

    assert {s["scheme"]: (s["kind"], s["values"]) for s in data["schemes"]} == {
        "vocab-event-class": ("enum", ["use", "victim_activated", "finding_clearance", "report"]),
        "vocab-outcome": (
            "enum",
            ["detonated", "not_detonated", "removed", "suspected", "false_alarm", "unknown"],
        ),
        "vocab-document-type": ("document", ["standard", "glossary", "report"]),
    }
    assert [role["id"] for role in data["roles"]] == ["event_class", "outcome", "ordnance_type", "actor"]
    assert data["provisional"] is True


def test_vocabularies_become_schemes_with_file_name_and_checksum_and_concepts_with_stable_ids() -> None:
    data, file_name, sha256 = load_vocabularies()
    raw = resources.files("landrelease_llm.ontology").joinpath("rules", "vocabularies.json").read_bytes()

    ontology = build_vocabularies(data, file_name, sha256, LANG)

    assert (file_name, sha256) == ("vocabularies.json", hashlib.sha256(raw).hexdigest())
    assert [(s.id, s.source_file, s.version) for s in ontology.schemes] == [
        ("vocab-event-class", "vocabularies.json", sha256),
        ("vocab-outcome", "vocabularies.json", sha256),
        ("vocab-document-type", "vocabularies.json", sha256),
    ]
    concepts = {c.id: c for part in ontology.parts for c in part.concepts}
    victim = concepts["vocab-event-class:victim_activated"]
    assert (victim.kind, victim.pref_label, victim.path, victim.attrs) == (
        "enum",
        "victim activated",
        ("victim activated",),
        {"provisional": True},
    )
    assert concepts["vocab-document-type:glossary"].kind == "document"
    assert len(concepts) == 4 + 6 + 3


def test_a_value_listed_twice_is_refused_naming_it() -> None:
    data = {
        "provisional": True,
        "schemes": [{"scheme": "v", "title": "V", "kind": "enum", "values": ["use", "use"]}],
        "roles": [],
    }

    with pytest.raises(ValueError) as excinfo:
        build_vocabularies(data, "v.json", "0" * 64, LANG)
    assert "'use'" in str(excinfo.value)


@pytest.fixture
def vocabulary_database(empty_database_url: str, alembic_config: Config) -> str:
    command.upgrade(alembic_config, "0003")
    return empty_database_url


def _rows(url: str, query: str) -> list[tuple]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return conn.execute(query).fetchall()


def _import(url: str) -> tuple[dict[str, int], dict[str, int]]:
    data, file_name, sha256 = load_vocabularies()
    with psycopg.connect(url, connect_timeout=5) as conn:
        counts = import_ontology(conn, build_vocabularies(data, file_name, sha256, LANG))
        roles = import_roles(conn, data["roles"])
    return counts, roles


@pytest.mark.db
def test_vocabularies_and_roles_load_idempotently_and_never_tag(vocabulary_database: str) -> None:
    counts, roles = _import(vocabulary_database)

    assert (counts["concepts_inserted"], roles["roles_inserted"]) == (13, 4)
    assert sorted(_rows(vocabulary_database, "SELECT id FROM rag.concept_role")) == [
        ("actor",),
        ("event_class",),
        ("ordnance_type",),
        ("outcome",),
    ]
    assert _rows(vocabulary_database, "SELECT count(*) FROM ontology.concept_label WHERE use_for_tagging") == [(0,)]

    counts, roles = _import(vocabulary_database)

    assert set(counts.values()) == {0}
    assert set(roles.values()) == {0}


@pytest.mark.db
def test_an_extraction_carries_event_class_outcome_and_ordnance_type_as_three_concepts_in_three_roles(
    vocabulary_database: str,
) -> None:
    _import(vocabulary_database)
    with psycopg.connect(vocabulary_database, connect_timeout=5) as conn:
        conn.execute("INSERT INTO ontology.scheme (id, title) VALUES ('t-mine', 'Test mines')")
        conn.execute(
            "INSERT INTO ontology.concept (id, scheme_id, kind, pref_label_en, path, depth) "
            "VALUES ('t-mine:pmn 2 mine', 't-mine', 'item_model', 'PMN-2 Mine', '{PMN-2 Mine}', 1)"
        )
        conn.execute(
            "INSERT INTO rag.document (sha256, source_uri, lang, parser, parser_version) "
            "VALUES ('test-sha', 'test://doc', 'en', 'manual', '0')"
        )
        conn.execute(
            "INSERT INTO rag.chunk (document_id, seq, lang, content, content_norm) "
            "SELECT id, 1, 'en', 'A PMN-2 detonated.', 'a pmn 2 detonated.' FROM rag.document"
        )
        conn.execute(
            "INSERT INTO rag.extraction_run (model, provider, prompt_version, code_revision, python_version, "
            "ontology_source_file, ontology_sha256, started_at) "
            "VALUES ('m', 'p', 'v1', 'abc', '3.14.6', 'vocabularies.json', repeat('0', 64), now())"
        )
        conn.execute(
            "INSERT INTO rag.extraction (run_id, chunk_id, surface_text, char_start, char_end, lang, status, grounded) "
            "SELECT r.id, c.id, 'A PMN-2 detonated.', 0, 18, 'en', 'unresolved', true "
            "FROM rag.extraction_run r, rag.chunk c"
        )
        conn.execute(
            "INSERT INTO rag.extraction_concept (extraction_id, concept_id, role) "
            "SELECT e.id, v.concept_id, v.role FROM rag.extraction e, (VALUES "
            "('vocab-event-class:victim_activated', 'event_class'), "
            "('vocab-outcome:detonated', 'outcome'), "
            "('t-mine:pmn 2 mine', 'ordnance_type')) AS v(concept_id, role)"
        )

    assert sorted(_rows(vocabulary_database, "SELECT role, concept_id FROM rag.extraction_concept")) == [
        ("event_class", "vocab-event-class:victim_activated"),
        ("ordnance_type", "t-mine:pmn 2 mine"),
        ("outcome", "vocab-outcome:detonated"),
    ]

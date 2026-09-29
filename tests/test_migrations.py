# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Alembic revisions, from an empty database up and back down.

Tests marked `db` run against the owner's local test container, each on a freshly created
database. The others load a revision file directly and open no connection.
"""

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from catalog import snapshot
from sqlalchemy.exc import IntegrityError

from landrelease_llm.database import GuardError

REPO = Path(__file__).resolve().parents[1]
VERSIONS = REPO / "migrations" / "versions"
RAG_SCHEMA_SHA256 = "5d5bac863fdf9ec1050cfe806d3beceac1192145da8fc709406126bbed01e9f5"

BASELINE_TABLES = [
    ("ontology", "concept", "r"),
    ("ontology", "concept_broader", "r"),
    ("ontology", "concept_embedding", "r"),
    ("ontology", "concept_facet", "r"),
    ("ontology", "concept_label", "r"),
    ("ontology", "concept_relation", "r"),
    ("ontology", "scheme", "r"),
    ("rag", "alembic_version", "r"),
    ("rag", "chunk", "r"),
    ("rag", "chunk_concept", "r"),
    ("rag", "chunk_embedding", "r"),
    ("rag", "document", "r"),
    ("rag", "document_entity", "r"),
    ("rag", "embedding_model", "r"),
]
BASELINE_INDEXES = {
    "chunk_bm25_en",
    "chunk_bm25_ar",
    "chunk_embedding_bgem3_hnsw",
    "concept_scheme_id_idx",
    "concept_label_label_norm_idx",
    "concept_facet_facet_value_idx",
    "concept_broader_broader_id_idx",
    "document_doc_type_idx",
    "document_country_doc_date_idx",
    "document_footprint_idx",
    "chunk_concept_concept_id_idx",
}


def _load_revision(filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(filename.removesuffix(".py"), VERSIONS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _snapshot(url: str) -> dict[str, list[tuple[str, ...]]]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return snapshot(conn)


def _rows(url: str, query: str) -> list[tuple]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return conn.execute(query).fetchall()


def _execute(url: str, *statements: str) -> None:
    """Run the statements in one transaction and commit it."""
    with psycopg.connect(url, connect_timeout=5) as conn:
        for statement in statements:
            conn.execute(statement)


class _FakeOp:
    """Stands in for `alembic.op`: a bind with the given connection facts; records statements."""

    def __init__(self, host: str, port: int, dbname: str) -> None:
        info = SimpleNamespace(host=host, port=port, dbname=dbname)
        self._bind = SimpleNamespace(connection=SimpleNamespace(dbapi_connection=SimpleNamespace(info=info)))
        self.executed: list[object] = []

    def get_bind(self) -> SimpleNamespace:
        return self._bind

    def execute(self, statement: object) -> None:
        self.executed.append(statement)


def test_baseline_file_and_revision_0001_pin_the_same_checksum() -> None:
    revision = _load_revision("0001_baseline.py")
    assert hashlib.sha256((REPO / "db" / "rag_schema.sql").read_bytes()).hexdigest() == RAG_SCHEMA_SHA256
    assert revision.RAG_SCHEMA_SHA256 == RAG_SCHEMA_SHA256


def test_downgrade_0001_refuses_a_database_not_ending_in_test_before_any_statement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revision = _load_revision("0001_baseline.py")
    fake = _FakeOp(host="localhost", port=5433, dbname="landrelease")
    monkeypatch.setattr(revision, "op", fake)

    with pytest.raises(GuardError) as excinfo:
        revision.downgrade()

    assert "'landrelease'" in str(excinfo.value)
    assert fake.executed == []


@pytest.mark.db
def test_empty_test_database_holds_only_plpgsql_and_schema_public(empty_database_url: str) -> None:
    assert _snapshot(empty_database_url) == {
        "extensions": [("plpgsql",)],
        "schemas": [("public",)],
        "relations": [],
        "columns": [],
        "constraints": [],
        "indexes": [],
        "functions": [],
    }


@pytest.mark.db
def test_upgrade_0001_from_empty_creates_the_baseline(empty_database_url: str, alembic_config: Config) -> None:
    command.upgrade(alembic_config, "0001")
    after = _snapshot(empty_database_url)

    assert after["extensions"] == [("pg_textsearch",), ("plpgsql",), ("postgis",), ("vector",)]
    assert after["schemas"] == [("ontology",), ("public",), ("rag",)]
    assert [r for r in after["relations"] if r[2] == "r"] == BASELINE_TABLES
    assert [r for r in after["relations"] if r[2] == "v"] == [("ontology", "ambiguous_label", "v")]
    assert after["functions"] == [("ontology", "descendants", "root text")]
    assert BASELINE_INDEXES <= {name for _, name, _ in after["indexes"]}
    assert _rows(empty_database_url, "SELECT id, name, dims, active FROM rag.embedding_model") == [
        (1, "BAAI/bge-m3", 1024, True)
    ]


@pytest.mark.db
def test_version_table_is_rag_alembic_version_holding_0001(empty_database_url: str, alembic_config: Config) -> None:
    command.upgrade(alembic_config, "0001")

    assert _rows(empty_database_url, "SELECT version_num FROM rag.alembic_version") == [("0001",)]
    assert _rows(empty_database_url, "SELECT to_regclass('public.alembic_version')") == [(None,)]


@pytest.mark.db
def test_downgrade_base_leaves_only_an_empty_rag_alembic_version(
    empty_database_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0001")
    command.downgrade(alembic_config, "base")
    after = _snapshot(empty_database_url)

    assert after["extensions"] == [("plpgsql",)]
    assert after["schemas"] == [("public",), ("rag",)]
    assert after["relations"] == [("rag", "alembic_version", "r")]
    assert after["functions"] == []
    assert _rows(empty_database_url, "SELECT count(*) FROM rag.alembic_version") == [(0,)]


# db/migrations/002_multilingual.sql:134-138, verbatim.
VERIFICATION_QUERY_002 = """SELECT conrelid::regclass AS table_name, conname
FROM pg_constraint
WHERE contype = 'c'
  AND conrelid::regclass::text IN ('rag.document', 'rag.chunk', 'ontology.concept_label')
  AND pg_get_constraintdef(oid) ILIKE '%lang%';"""

TEST_SCHEME = "INSERT INTO ontology.scheme (id, title) VALUES ('t', 'Test vocabulary')"
TEST_CONCEPT_0001 = (
    "INSERT INTO ontology.concept (id, scheme_id, kind, pref_label_en, definition_en, definition_ar, path, depth) "
    "VALUES ('T-1', 't', 'entity', 'Test concept', 'A test definition.', 'تعريف تجريبي', '{Test concept}', 1)"
)
TEST_DOCUMENT = (
    "INSERT INTO rag.document (sha256, source_uri, lang, parser, parser_version) "
    "VALUES ('test-sha', 'test://doc', '{lang}', 'manual', '0')"
)


@pytest.mark.db
def test_002_verification_query_finds_three_language_checks_at_0001_and_none_at_0002(
    empty_database_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0001")
    assert sorted(_rows(empty_database_url, VERIFICATION_QUERY_002)) == [
        ("ontology.concept_label", "concept_label_lang_check"),
        ("rag.chunk", "chunk_lang_check"),
        ("rag.document", "document_lang_check"),
    ]

    command.upgrade(alembic_config, "0002")
    assert _rows(empty_database_url, VERIFICATION_QUERY_002) == []


@pytest.mark.db
def test_upgrade_0002_registers_five_languages_with_sorani_inactive(
    empty_database_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0002")

    query = "SELECT code, name, script, ts_config::text, active FROM ref.language ORDER BY code"
    assert _rows(empty_database_url, query) == [
        ("ar", "Arabic", "Arab", "arabic", True),
        ("ckb", "Central Kurdish (Sorani)", "Arab", "simple", False),
        ("en", "English", "Latn", "english", True),
        ("mul", "Multiple languages", None, "simple", True),
        ("und", "Undetermined / neutral", None, "simple", True),
    ]


@pytest.mark.db
def test_document_language_mixed_becomes_mul_at_0002_and_mixed_again_after_downgrade(
    empty_database_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0001")
    _execute(empty_database_url, TEST_DOCUMENT.format(lang="mixed"))

    command.upgrade(alembic_config, "0002")
    assert _rows(empty_database_url, "SELECT lang FROM rag.document") == [("mul",)]

    command.downgrade(alembic_config, "0001")
    assert _rows(empty_database_url, "SELECT lang FROM rag.document") == [("mixed",)]


@pytest.mark.db
def test_definitions_move_to_concept_definition_at_0002_and_back_to_columns_after_downgrade(
    empty_database_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0001")
    _execute(empty_database_url, TEST_SCHEME, TEST_CONCEPT_0001)

    command.upgrade(alembic_config, "0002")
    assert _rows(
        empty_database_url, "SELECT concept_id, lang, definition FROM ontology.concept_definition ORDER BY lang"
    ) == [("T-1", "ar", "تعريف تجريبي"), ("T-1", "en", "A test definition.")]

    command.downgrade(alembic_config, "0001")
    assert _rows(empty_database_url, "SELECT id, definition_en, definition_ar FROM ontology.concept") == [
        ("T-1", "A test definition.", "تعريف تجريبي")
    ]


@pytest.mark.db
def test_downgrade_0001_from_0002_restores_the_0001_catalog(empty_database_url: str, alembic_config: Config) -> None:
    command.upgrade(alembic_config, "0001")
    at_0001 = _snapshot(empty_database_url)

    command.upgrade(alembic_config, "0002")
    command.downgrade(alembic_config, "0001")

    assert _snapshot(empty_database_url) == at_0001


@pytest.mark.db
def test_downgrade_0001_refuses_a_definition_in_another_language_naming_it(
    empty_database_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0001")
    _execute(empty_database_url, TEST_SCHEME, TEST_CONCEPT_0001)
    command.upgrade(alembic_config, "0002")
    _execute(
        empty_database_url,
        "INSERT INTO ontology.concept_definition (concept_id, lang, definition) VALUES ('T-1', 'ckb', 'پێناسە')",
    )

    with pytest.raises(RuntimeError) as excinfo:
        command.downgrade(alembic_config, "0001")

    assert "'T-1'" in str(excinfo.value)
    assert "'ckb'" in str(excinfo.value)
    assert _rows(empty_database_url, "SELECT version_num FROM rag.alembic_version") == [("0002",)]


@pytest.mark.db
def test_downgrade_0001_refuses_a_document_language_the_old_check_does_not_allow(
    empty_database_url: str, alembic_config: Config
) -> None:
    command.upgrade(alembic_config, "0002")
    _execute(empty_database_url, TEST_DOCUMENT.format(lang="und"))

    with pytest.raises(IntegrityError) as excinfo:
        command.downgrade(alembic_config, "0001")

    assert "document_lang_check" in str(excinfo.value)
    assert _rows(empty_database_url, "SELECT version_num FROM rag.alembic_version") == [("0002",)]

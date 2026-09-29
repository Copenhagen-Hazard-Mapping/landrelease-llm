# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Comparing production's catalog with revision 0001's, on synthetic snapshots.

No database: the snapshots are written out here as literals.
"""

import pytest

from landrelease_llm.catalog import differences, restrict
from landrelease_llm.database import ConfigError, production_url

REFERENCE = {
    "extensions": [("pg_textsearch",), ("plpgsql",), ("postgis",), ("vector",)],
    "schemas": [("ontology",), ("public",), ("rag",)],
    "relations": [("ontology", "scheme", "r"), ("rag", "alembic_version", "r"), ("rag", "chunk", "r")],
    "columns": [
        ("ontology", "scheme", "id", "text", "true", "", ""),
        ("rag", "alembic_version", "version_num", "character varying(32)", "true", "", ""),
        ("rag", "chunk", "content", "text", "true", "", ""),
    ],
    "constraints": [
        ("rag", "alembic_version", "alembic_version_pkc", "PRIMARY KEY (version_num)"),
        ("rag", "chunk", "chunk_pkey", "PRIMARY KEY (id)"),
    ],
    "indexes": [
        ("rag", "alembic_version_pkc", "CREATE UNIQUE INDEX alembic_version_pkc ON rag.alembic_version ..."),
        ("rag", "chunk_pkey", "CREATE UNIQUE INDEX chunk_pkey ON rag.chunk USING btree (id)"),
    ],
    "functions": [("ontology", "descendants", "root text")],
}


def _production(**changes: list[tuple[str, ...]]) -> dict[str, list[tuple[str, ...]]]:
    """Production as it would be before stamping: the reference without the version table, plus changes."""
    snap = {part: [row for row in rows if "alembic_version" not in "".join(row)] for part, rows in REFERENCE.items()}
    return {**snap, **changes}


def test_production_equal_to_the_reference_has_no_differences() -> None:
    assert differences(restrict(REFERENCE), restrict(_production())) == []


def test_restrict_keeps_rag_and_ontology_and_drops_extensions_other_schemas_and_the_version_table() -> None:
    production = _production(
        extensions=[("plpgsql",), ("postgis",), ("postgis_topology",), ("vector",)],
        schemas=[("ml",), ("ontology",), ("public",), ("rag",), ("topology",)],
        relations=[
            ("ml", "model", "r"),
            ("ontology", "scheme", "r"),
            ("rag", "chunk", "r"),
            ("topology", "layer", "r"),
        ],
    )

    restricted = restrict(production)

    assert "extensions" not in restricted
    assert restricted["schemas"] == [("ontology",), ("rag",)]
    assert restricted["relations"] == [("ontology", "scheme", "r"), ("rag", "chunk", "r")]
    assert restrict(REFERENCE)["constraints"] == [("rag", "chunk", "chunk_pkey", "PRIMARY KEY (id)")]
    assert differences(restrict(REFERENCE), restricted) == []


def test_a_column_missing_in_production_is_named() -> None:
    production = _production(
        columns=[("ontology", "scheme", "id", "text", "true", "", "")],
    )

    assert differences(restrict(REFERENCE), restrict(production)) == [
        "columns: missing in production: ('rag', 'chunk', 'content', 'text', 'true', '', '')"
    ]


def test_an_object_only_in_production_is_named() -> None:
    production = _production(
        relations=[("ontology", "scheme", "r"), ("rag", "chunk", "r"), ("rag", "chunk_extra", "r")],
    )

    assert differences(restrict(REFERENCE), restrict(production)) == [
        "relations: only in production: ('rag', 'chunk_extra', 'r')"
    ]


def test_production_url_comes_from_the_process_environment_or_is_refused() -> None:
    assert production_url({"DATABASE_URL": "postgresql://u@db.example.org:5432/landrelease"}) == (
        "postgresql://u@db.example.org:5432/landrelease"
    )
    with pytest.raises(ConfigError) as excinfo:
        production_url({})
    assert "DATABASE_URL" in str(excinfo.value)

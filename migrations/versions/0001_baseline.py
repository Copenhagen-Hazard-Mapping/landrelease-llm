# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Baseline: schemas rag and ontology as db/rag_schema.sql creates them.

Production already has this state and is stamped at 0001 by the owner, never upgraded to it.
The upgrade runs the file as it stands, after checking it against the pinned checksum. The
downgrade refuses to run on anything but the local test container: it is for tests only.

Revision ID: 0001
Revises:
Create Date: 2026-09-28
"""

import hashlib
from pathlib import Path

from alembic import op

from landrelease_llm.database import guard_connection

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

RAG_SCHEMA = Path(__file__).resolve().parents[2] / "db" / "rag_schema.sql"
RAG_SCHEMA_SHA256 = "5d5bac863fdf9ec1050cfe806d3beceac1192145da8fc709406126bbed01e9f5"

# Reverse of db/rag_schema.sql, leaving schema rag, which holds the version table.
DOWNGRADE = (
    "DROP VIEW ontology.ambiguous_label",
    "DROP FUNCTION ontology.descendants(text)",
    (
        "DROP TABLE rag.chunk_concept, rag.chunk_embedding, rag.chunk, rag.document_entity, rag.document, "
        "ontology.concept_embedding, rag.embedding_model, ontology.concept_broader, ontology.concept_relation, "
        "ontology.concept_facet, ontology.concept_label, ontology.concept, ontology.scheme"
    ),
    "DROP SCHEMA ontology",
    "DROP EXTENSION pg_textsearch",
    "DROP EXTENSION vector",
    "DROP EXTENSION postgis",
)


def upgrade() -> None:
    script = RAG_SCHEMA.read_bytes()
    digest = hashlib.sha256(script).hexdigest()
    if digest != RAG_SCHEMA_SHA256:
        raise RuntimeError(
            f"{RAG_SCHEMA} has SHA-256 {digest}, revision 0001 pins {RAG_SCHEMA_SHA256}; "
            "the stamped baseline must not change — put schema changes in a new revision"
        )
    # Sent without parameters, so psycopg leaves the %(name)s placeholders in the file's comments alone.
    op.get_bind().exec_driver_sql(script.decode("utf-8"), execution_options={"no_parameters": True})


def downgrade() -> None:
    info = op.get_bind().connection.dbapi_connection.info
    guard_connection(info.host, info.port, info.dbname)
    for statement in DOWNGRADE:
        op.execute(statement)

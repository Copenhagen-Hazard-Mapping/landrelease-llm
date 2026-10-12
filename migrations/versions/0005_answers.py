# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The answer record: every answer of the answer interface, and every failed call (Gate 1, Q5, owner, 2026-10-08).

Adds `rag.answer` — the question, its language and filters, the retrieval parameters, the provider and the base
URL's host (never the key), the model as requested and as returned, the prompt version, the answer with its
citations, citations outside the set, flags and the "not in the sources" state, the token counts (NULL when the
provider reported none), the latency, the code revision, and for a failed call its error class only, without any
message text. A row has either an answer text or an error class, never both. `rag.answer_source` holds the numbered
sources sent, with a snapshot of document title, heading path, pages and sensitivity, so a record still reads after
a re-ingestion: its chunk reference becomes NULL (`ON DELETE SET NULL`) — a recorded answer never blocks
re-ingestion, unlike a grade (F10). The downgrade drops both tables.

Revision ID: 0005
Revises: 0004
Create Date: 2026-10-09
"""

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

UPGRADE = (
    """CREATE TABLE rag.answer (
        id                 bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        asked_at           timestamptz NOT NULL DEFAULT now(),
        question           text NOT NULL,
        lang               text NOT NULL REFERENCES ref.language (code),
        filters            jsonb NOT NULL DEFAULT '{}',
        retrieval          jsonb NOT NULL DEFAULT '{}',
        provider           text NOT NULL,
        base_url_host      text NOT NULL,
        model_requested    text NOT NULL,
        model_returned     text,
        prompt_version     text NOT NULL,
        answer_text        text,
        not_in_sources     boolean,
        citations          int[] NOT NULL DEFAULT '{}',
        citations_outside  int[] NOT NULL DEFAULT '{}',
        flags              text[] NOT NULL DEFAULT '{}'
                           CHECK (flags <@ ARRAY['citation_outside_set', 'no_citation', 'truncated']),
        prompt_tokens      int CHECK (prompt_tokens >= 0),
        completion_tokens  int CHECK (completion_tokens >= 0),
        latency_ms         int NOT NULL CHECK (latency_ms >= 0),
        code_revision      text NOT NULL,
        error_class        text,
        CHECK ((answer_text IS NULL) <> (error_class IS NULL))
    )""",
    """CREATE TABLE rag.answer_source (
        answer_id       bigint NOT NULL REFERENCES rag.answer ON DELETE CASCADE,
        n               int    NOT NULL CHECK (n >= 1),
        rank            int    NOT NULL CHECK (rank >= 1),
        chunk_id        bigint REFERENCES rag.chunk ON DELETE SET NULL,
        score           double precision,
        document_title  text   NOT NULL,
        heading_path    text[] NOT NULL DEFAULT '{}',
        page_from       int,
        page_to         int,
        sensitivity     text   NOT NULL,
        PRIMARY KEY (answer_id, n)
    )""",
    "CREATE INDEX answer_source_chunk_idx ON rag.answer_source (chunk_id)",
)

DOWNGRADE = ("DROP TABLE rag.answer_source, rag.answer",)


def _run(statements: tuple[str, ...]) -> None:
    # Sent without parameters, as in 0002 to 0004, so no character in the SQL is read as a placeholder.
    bind = op.get_bind()
    for statement in statements:
        bind.exec_driver_sql(statement, execution_options={"no_parameters": True})


def upgrade() -> None:
    _run(UPGRADE)


def downgrade() -> None:
    _run(DOWNGRADE)

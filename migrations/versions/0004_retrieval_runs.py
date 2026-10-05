# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Retrieval runs and their ranked results; grades 0 to 2; one question per set; questions without an
expected answer.

Adds `rag.retrieval_run` — one row per method run over a question set, with its parameters, the exact
interpreter version, the code revision, library versions and metrics — and `rag.retrieval_result`, the
ranked chunks per question. A result row goes with its chunk (`ON DELETE CASCADE`): it is recomputable
from the run, whose stored metrics stay; a graded chunk still cannot be deleted, as revision 0003 set it
(owner, 2026-10-05). Grades are limited to 0, 1 and 2; a question is stored once per query set; and
`answer_expected` marks a question with no expected answer, which the evaluation reports apart from the
metrics. The downgrade restores 0003's catalog and drops what this revision added, the mark included.

Revision ID: 0004
Revises: 0003
Create Date: 2026-10-05
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

UPGRADE = (
    """CREATE TABLE rag.retrieval_run (
        id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        query_set           text NOT NULL,
        method              text NOT NULL,
        parameters          jsonb NOT NULL DEFAULT '{}',
        embedding_model_id  smallint REFERENCES rag.embedding_model,
        code_revision       text NOT NULL,
        python_version      text NOT NULL,
        library_versions    jsonb NOT NULL DEFAULT '{}',
        metrics             jsonb NOT NULL DEFAULT '{}',
        started_at          timestamptz NOT NULL,
        finished_at         timestamptz,
        CHECK (finished_at IS NULL OR finished_at >= started_at)
    )""",
    """CREATE TABLE rag.retrieval_result (
        run_id    bigint NOT NULL REFERENCES rag.retrieval_run ON DELETE CASCADE,
        query_id  bigint NOT NULL REFERENCES rag.eval_query ON DELETE CASCADE,
        rank      int    NOT NULL CHECK (rank >= 1),
        chunk_id  bigint NOT NULL REFERENCES rag.chunk ON DELETE CASCADE,
        score     double precision,
        PRIMARY KEY (run_id, query_id, rank),
        UNIQUE (run_id, query_id, chunk_id)
    )""",
    "CREATE INDEX retrieval_result_chunk_idx ON rag.retrieval_result (chunk_id)",
    (
        "ALTER TABLE rag.eval_judgment DROP CONSTRAINT eval_judgment_grade_check, "
        "ADD CONSTRAINT eval_judgment_grade_check CHECK (grade BETWEEN 0 AND 2)"
    ),
    (
        "ALTER TABLE rag.eval_query ADD COLUMN answer_expected boolean NOT NULL DEFAULT true, "
        "ADD CONSTRAINT eval_query_set_question_key UNIQUE (query_set, question)"
    ),
)

DOWNGRADE = (
    "ALTER TABLE rag.eval_query DROP CONSTRAINT eval_query_set_question_key, DROP COLUMN answer_expected",
    (
        "ALTER TABLE rag.eval_judgment DROP CONSTRAINT eval_judgment_grade_check, "
        "ADD CONSTRAINT eval_judgment_grade_check CHECK (grade >= 0)"
    ),
    "DROP TABLE rag.retrieval_result, rag.retrieval_run",
)


def _run(statements: tuple[str, ...]) -> None:
    # Sent without parameters, as in 0002 and 0003, so no character in the SQL is read as a placeholder.
    bind = op.get_bind()
    for statement in statements:
        bind.exec_driver_sql(statement, execution_options={"no_parameters": True})


def upgrade() -> None:
    _run(UPGRADE)


def downgrade() -> None:
    _run(DOWNGRADE)

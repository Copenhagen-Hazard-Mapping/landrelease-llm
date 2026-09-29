# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Extraction and evaluation: runs, extractions with concepts in roles, gold annotations, questions.

Adds the tables an extraction run writes (`extraction_run`, `extraction`, `extraction_concept`),
the reference annotations it is scored against (`gold_annotation`, `gold_annotation_concept`), the
roles a concept can play (`concept_role` — roles are rows, none seeded), retrieval questions with
graded chunks (`eval_query`, `eval_judgment`), and character offsets on `rag.chunk`.

Coordinates, places and dates are stored as written and as parsed; an invalid value is flagged,
never dropped. Offsets are half-open, `0 <= start < end`. The retrieval-evaluation run table is not
here: it belongs to P4. The downgrade drops everything this revision added.

Revision ID: 0003
Revises: 0002
Create Date: 2026-09-29
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

# Columns an extraction and a gold annotation share: place, coordinates and date as written and as
# parsed, location precision, status. The last line is the coordinates' flag rule: a validity flag
# exactly when coordinates were written.
_LOCATED_FIELDS = """
        place_text          text,
        coords_text         text,
        coords_point        geometry(Point, 4326),
        coords_valid        boolean,
        location_precision  text CHECK (location_precision IN ('exact_point', 'named_place', 'admin_area')),
        place_id            bigint REFERENCES ref.place,
        geom                geometry(Geometry, 4326),
        date_text           text,
        date_norm           text CHECK (date_norm ~ '^[0-9]{4}(-(0[1-9]|1[0-2])(-(0[1-9]|[12][0-9]|3[01]))?)?$'),
        date_calendar       text,
        status              text NOT NULL CHECK (status IN ('resolved', 'unresolved')),
        CHECK ((coords_text IS NULL) = (coords_valid IS NULL))"""

UPGRADE = (
    """CREATE TABLE rag.extraction_run (
        id                    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        model                 text NOT NULL,
        provider              text NOT NULL,
        prompt_version        text NOT NULL,
        parameters            jsonb NOT NULL DEFAULT '{}',
        code_revision         text NOT NULL,
        python_version        text NOT NULL,
        ontology_source_file  text NOT NULL,
        ontology_sha256       text NOT NULL,
        started_at            timestamptz NOT NULL,
        finished_at           timestamptz,
        CHECK (finished_at IS NULL OR finished_at >= started_at)
    )""",
    """CREATE TABLE rag.concept_role (
        id           text PRIMARY KEY,
        description  text
    )""",
    f"""CREATE TABLE rag.extraction (
        id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        run_id        bigint NOT NULL REFERENCES rag.extraction_run,
        chunk_id      bigint NOT NULL REFERENCES rag.chunk ON DELETE RESTRICT,
        surface_text  text NOT NULL,
        char_start    int NOT NULL,
        char_end      int NOT NULL,
        lang          text NOT NULL REFERENCES ref.language (code),
        confidence    real CHECK (confidence BETWEEN 0 AND 1),
        grounded      boolean NOT NULL,
        CHECK (0 <= char_start AND char_start < char_end),{_LOCATED_FIELDS}
    )""",
    """CREATE TABLE rag.extraction_concept (
        extraction_id  bigint NOT NULL REFERENCES rag.extraction ON DELETE CASCADE,
        concept_id     text   NOT NULL REFERENCES ontology.concept ON UPDATE CASCADE,
        role           text   NOT NULL REFERENCES rag.concept_role ON UPDATE CASCADE,
        PRIMARY KEY (extraction_id, concept_id, role)
    )""",
    f"""CREATE TABLE rag.gold_annotation (
        id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        document_id   bigint NOT NULL REFERENCES rag.document ON DELETE RESTRICT,
        chunk_id      bigint REFERENCES rag.chunk ON DELETE RESTRICT,
        surface_text  text,
        char_start    int,
        char_end      int,
        lang          text NOT NULL REFERENCES ref.language (code),
        origin        text NOT NULL CHECK (origin IN ('parser', 'manual')),
        annotator     text,
        created_at    timestamptz NOT NULL DEFAULT now(),
        CHECK ((char_start IS NULL AND char_end IS NULL)
               OR (chunk_id IS NOT NULL AND 0 <= char_start AND char_start < char_end)),
        CHECK ((origin = 'manual') = (annotator IS NOT NULL)),{_LOCATED_FIELDS}
    )""",
    """CREATE TABLE rag.gold_annotation_concept (
        gold_annotation_id  bigint NOT NULL REFERENCES rag.gold_annotation ON DELETE CASCADE,
        concept_id          text   NOT NULL REFERENCES ontology.concept ON UPDATE CASCADE,
        role                text   NOT NULL REFERENCES rag.concept_role ON UPDATE CASCADE,
        PRIMARY KEY (gold_annotation_id, concept_id, role)
    )""",
    """CREATE TABLE rag.eval_query (
        id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        query_set  text NOT NULL,
        question   text NOT NULL,
        lang       text NOT NULL REFERENCES ref.language (code),
        author     text NOT NULL
    )""",
    """CREATE TABLE rag.eval_judgment (
        query_id  bigint   NOT NULL REFERENCES rag.eval_query ON DELETE CASCADE,
        chunk_id  bigint   NOT NULL REFERENCES rag.chunk ON DELETE RESTRICT,
        grade     smallint NOT NULL CHECK (grade >= 0),
        PRIMARY KEY (query_id, chunk_id)
    )""",
    """ALTER TABLE rag.chunk
        ADD COLUMN char_start int,
        ADD COLUMN char_end int,
        ADD CONSTRAINT chunk_offsets_check CHECK (
            (char_start IS NULL AND char_end IS NULL) OR (0 <= char_start AND char_start < char_end))""",
)

DOWNGRADE = (
    "ALTER TABLE rag.chunk DROP CONSTRAINT chunk_offsets_check, DROP COLUMN char_start, DROP COLUMN char_end",
    (
        "DROP TABLE rag.eval_judgment, rag.eval_query, rag.gold_annotation_concept, rag.gold_annotation, "
        "rag.extraction_concept, rag.extraction, rag.concept_role, rag.extraction_run"
    ),
)


def _run(statements: tuple[str, ...]) -> None:
    # Sent without parameters, as in 0002, so no character in the SQL is read as a placeholder.
    bind = op.get_bind()
    for statement in statements:
        bind.exec_driver_sql(statement, execution_options={"no_parameters": True})


def upgrade() -> None:
    _run(UPGRADE)


def downgrade() -> None:
    _run(DOWNGRADE)

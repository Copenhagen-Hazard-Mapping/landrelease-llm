# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The record extraction's runs and records (P5b, Gate 1 package C, owner, 2026-10-15): schema `extraction`.

- `extraction.runs`: one row per loaded run directory. The source's fixed key (`source_key`) beside the attribution
  line as written, the code revision, prompt version, model and digest, the selection's mode, start and end, the
  counts, every input's SHA-256, the whole manifest, and the whole `metrics.json` (NULL until evaluated).
- `extraction.records`: one row per row of the run's `extraction.csv` — the status, the four concepts by stable ID
  and label, `legacy_ordnance`, the six counts, the event class, the place and the thirteen confidences. A failed
  record is stored as `extraction.csv` writes it: no concept, `legacy_ordnance` unclear, no count, no event class,
  the place unresolved without a reason, no confidence.
- `extraction.current`: per source key the run that stands for it; `records_current` the records of those runs.
  Both carry the key in their composite foreign keys, so a record or a current row cannot name another source's run.

Never stored: a geometry, a coordinate, evidence, a description, an interim ID.

**The 0003 tables are a different thing.** `rag.extraction_run`, `rag.extraction` and `rag.extraction_concept` are
for prose documents: one row per text span of a `rag.chunk`, with the surface text and its offsets, a confidence
from 0 to 1, place, coordinates and dates as written, and concepts in roles referencing `ontology.concept` by its
**interim** ID. No code writes them today, and this schema neither reads nor references them. The later prose
extraction may use them or merge them with this schema; it would have to map interim IDs to stable IDs and settle
whether quotes may be stored.

Applied by the owner to `landrelease_llm_dev` (`alembic -x target=dev upgrade head`); the server stays at 0005 until
the owner applies 0006 there after Gate 1. The downgrade drops schema `extraction` and nothing else.

Revision ID: 0006
Revises: 0005
Create Date: 2026-10-15
"""

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

CONCEPTS = ("weapon_type", "activation", "target", "perpetrator")
COUNTS = ("civilians_killed", "civilians_injured", "armed_killed", "armed_injured", "killed_total", "injured_total")
CONFIDENCES = tuple(f"{name}_confidence" for name in (*CONCEPTS, "legacy_ordnance", *COUNTS, "event_class", "place"))


def _lines(template: str, names: tuple[str, ...]) -> str:
    return ",\n        ".join(template.format(name=name) for name in names)


def _all_null(names: tuple[str, ...]) -> str:
    return " AND ".join(f"{name} IS NULL" for name in names)


RECORDS = f"""CREATE TABLE extraction.records (
        run_id                 text NOT NULL,
        source_key             text NOT NULL,
        event_id               text NOT NULL,
        status                 text NOT NULL CHECK (status IN ('extracted', 'failed')),
        {_lines("{name}_stable_id text", CONCEPTS)},
        {_lines("{name}_label text", CONCEPTS)},
        legacy_ordnance        text NOT NULL CHECK (legacy_ordnance IN ('yes', 'no', 'unclear')),
        {_lines("{name} integer CHECK ({name} >= 0)", COUNTS)},
        event_class            text CHECK (event_class IN ('use', 'victim_activated')),
        place_status           text NOT NULL CHECK (place_status IN ('resolved', 'unresolved')),
        place_reason           text,
        area_id                text,
        area_name              text,
        area_level             text CHECK (area_level IN ('ADM1', 'ADM2')),
        province               text,
        {_lines("{name} text CHECK ({name} IN ('high', 'medium', 'low'))", CONFIDENCES)},
        PRIMARY KEY (run_id, event_id),
        FOREIGN KEY (run_id, source_key) REFERENCES extraction.runs (run_id, source_key) ON DELETE CASCADE,
        {_lines("CHECK (({name}_stable_id IS NULL) = ({name}_label IS NULL))", CONCEPTS)},
        CHECK ((place_status = 'resolved') = (area_id IS NOT NULL)),
        CHECK ((area_id IS NULL) = (area_name IS NULL) AND (area_id IS NULL) = (area_level IS NULL)),
        CONSTRAINT records_failed_check CHECK (status = 'extracted' OR (
            {_all_null(tuple(f"{name}_stable_id" for name in CONCEPTS))}
            AND legacy_ordnance = 'unclear' AND event_class IS NULL
            AND place_status = 'unresolved' AND place_reason IS NULL
            AND {_all_null(COUNTS)}
            AND {_all_null(CONFIDENCES)}))
    )"""

UPGRADE = (
    "CREATE SCHEMA extraction",
    """CREATE TABLE extraction.runs (
        run_id          text PRIMARY KEY CHECK (run_id ~ '^(pilot-)?[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9._-]+$'),
        source_key      text NOT NULL CHECK (source_key ~ '^[a-z][a-z0-9_]*$'),
        attribution     text NOT NULL,
        code_revision   text NOT NULL,
        prompt_version  text NOT NULL,
        model           text NOT NULL,
        model_digest    text NOT NULL CHECK (model_digest ~ '^[0-9a-f]{64}$'),
        selection       text NOT NULL CHECK (selection IN ('all', 'sample', 'pilot')),
        started         timestamptz NOT NULL,
        ended           timestamptz NOT NULL,
        counts          jsonb NOT NULL,
        input_hashes    jsonb NOT NULL,
        manifest        jsonb NOT NULL,
        metrics         jsonb,
        loaded_at       timestamptz NOT NULL DEFAULT now(),
        CHECK (ended >= started),
        UNIQUE (run_id, source_key)
    )""",
    RECORDS,
    """CREATE TABLE extraction.current (
        source_key  text PRIMARY KEY,
        run_id      text NOT NULL,
        set_at      timestamptz NOT NULL DEFAULT now(),
        FOREIGN KEY (run_id, source_key) REFERENCES extraction.runs (run_id, source_key) ON DELETE RESTRICT
    )""",
    """CREATE VIEW extraction.records_current AS
        SELECT r.* FROM extraction.records r
        JOIN extraction.current c ON c.run_id = r.run_id AND c.source_key = r.source_key""",
)

DOWNGRADE = (
    "DROP VIEW extraction.records_current",
    "DROP TABLE extraction.current, extraction.records, extraction.runs",
    "DROP SCHEMA extraction",  # without CASCADE: anything else in it stops the downgrade
)


def _run(statements: tuple[str, ...]) -> None:
    # Sent without parameters, as in 0002 to 0005, so no character in the SQL is read as a placeholder.
    bind = op.get_bind()
    for statement in statements:
        bind.exec_driver_sql(statement, execution_options={"no_parameters": True})


def upgrade() -> None:
    _run(UPGRADE)


def downgrade() -> None:
    _run(DOWNGRADE)

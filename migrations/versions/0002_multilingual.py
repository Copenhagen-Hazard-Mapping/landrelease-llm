# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Multilingual: language registry, per-language definitions, document terms, translations, gazetteer.

Ported from db/migrations/002_multilingual.sql statement by statement plus one copy: no `\\set`, no
own BEGIN/COMMIT (Alembic owns the transaction); its closing verification query is a test. The copy
moves every non-empty `definition_en` / `definition_ar` into `ontology.concept_definition` before the
columns are dropped — 002 dropped them uncopied, relying on empty tables. Sorani (`ckb`) is added,
inactive.

The downgrade restores the 0001 schema exactly, definitions copied back into their columns. It fails
loudly rather than lose data: on a definition in a language other than English or Arabic, and — through
the restored CHECKs — on a row whose language 0001 did not allow.

Revision ID: 0002
Revises: 0001
Create Date: 2026-09-29
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

# In the order of 002_multilingual.sql; the line numbers are that file's.
UPGRADE = (
    # :11-12
    "CREATE EXTENSION IF NOT EXISTS pg_trgm",
    "CREATE SCHEMA IF NOT EXISTS ref",
    # :19-31, plus Sorani, inactive
    """CREATE TABLE ref.language (
        code       text PRIMARY KEY,
        name       text NOT NULL,
        script     text,
        ts_config  regconfig NOT NULL DEFAULT 'simple',
        active     boolean NOT NULL DEFAULT false
    )""",
    """INSERT INTO ref.language (code, name, script, ts_config, active) VALUES
        ('en',  'English',                  'Latn', 'english', true),
        ('ar',  'Arabic',                   'Arab', 'arabic',  true),
        ('mul', 'Multiple languages',       NULL,   'simple',  true),
        ('und', 'Undetermined / neutral',   NULL,   'simple',  true),
        ('ckb', 'Central Kurdish (Sorani)', 'Arab', 'simple',  false)""",
    # :34-45
    "ALTER TABLE rag.document DROP CONSTRAINT IF EXISTS document_lang_check",
    "UPDATE rag.document SET lang = 'mul' WHERE lang = 'mixed'",
    "ALTER TABLE rag.document ADD CONSTRAINT document_lang_fk FOREIGN KEY (lang) REFERENCES ref.language (code)",
    "ALTER TABLE rag.chunk DROP CONSTRAINT IF EXISTS chunk_lang_check",
    "ALTER TABLE rag.chunk ADD CONSTRAINT chunk_lang_fk FOREIGN KEY (lang) REFERENCES ref.language (code)",
    "ALTER TABLE ontology.concept_label DROP CONSTRAINT IF EXISTS concept_label_lang_check",
    (
        "ALTER TABLE ontology.concept_label "
        "ADD CONSTRAINT concept_label_lang_fk FOREIGN KEY (lang) REFERENCES ref.language (code)"
    ),
    # :48-61
    """CREATE FUNCTION rag.ensure_bm25_index(p_lang text)
RETURNS text LANGUAGE plpgsql AS $$
DECLARE
    v_cfg regconfig;
    v_idx text := 'chunk_bm25_' || regexp_replace(lower(p_lang), '[^a-z0-9]', '_', 'g');
BEGIN
    SELECT ts_config INTO STRICT v_cfg FROM ref.language WHERE code = p_lang;
    EXECUTE format(
        'CREATE INDEX IF NOT EXISTS %I ON rag.chunk USING bm25 (content_norm) '
        'WITH (text_config = %L) WHERE lang = %L',
        v_idx, v_cfg::text, p_lang);
    RETURN v_idx;
END
$$""",
    # :68-75
    """CREATE TABLE ontology.concept_definition (
        concept_id  text NOT NULL REFERENCES ontology.concept
                      ON UPDATE CASCADE ON DELETE CASCADE,
        lang        text NOT NULL REFERENCES ref.language (code),
        definition  text NOT NULL,
        source_url  text,
        PRIMARY KEY (concept_id, lang)
    )""",
    # The one copy 002 does not make (owner, 2026-09-29).
    """INSERT INTO ontology.concept_definition (concept_id, lang, definition)
        SELECT id, 'en', definition_en FROM ontology.concept WHERE definition_en <> ''
        UNION ALL
        SELECT id, 'ar', definition_ar FROM ontology.concept WHERE definition_ar <> ''""",
    # :76
    "ALTER TABLE ontology.concept DROP COLUMN definition_en, DROP COLUMN definition_ar",
    # :81-84
    "ALTER TABLE rag.document ADD COLUMN source_org text, ADD COLUMN data_terms text",
    "CREATE INDEX ON rag.document (source_org)",
    # :89-97
    """CREATE TABLE rag.chunk_translation (
        chunk_id      bigint NOT NULL REFERENCES rag.chunk ON DELETE CASCADE,
        lang          text   NOT NULL REFERENCES ref.language (code),
        content       text   NOT NULL,
        content_norm  text   NOT NULL,
        method        text   NOT NULL,
        created_at    timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (chunk_id, lang)
    )""",
    # :103-116
    """CREATE TABLE ref.place (
        id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        country        char(2) NOT NULL,
        place_type     text NOT NULL,
        admin_level    smallint,
        pcode          text UNIQUE,
        parent_id      bigint REFERENCES ref.place,
        geom           geometry(Geometry, 4326),
        source         text NOT NULL,
        source_version text,
        source_id      text
    )""",
    "CREATE INDEX ON ref.place (country, place_type, admin_level)",
    "CREATE INDEX ON ref.place USING gist (geom)",
    # :118-126
    """CREATE TABLE ref.place_name (
        place_id   bigint NOT NULL REFERENCES ref.place ON DELETE CASCADE,
        name       text   NOT NULL,
        name_norm  text   NOT NULL,
        lang       text   NOT NULL REFERENCES ref.language (code),
        name_type  text   NOT NULL,
        PRIMARY KEY (place_id, name_norm, lang)
    )""",
    "CREATE INDEX ON ref.place_name USING gin (name_norm gin_trgm_ops)",
)

# The inverse, in reverse order; the CHECKs come back under the names and with the values of
# db/rag_schema.sql (:57, :149, :180).
DOWNGRADE = (
    "DROP TABLE ref.place_name",
    "DROP TABLE ref.place",
    "DROP TABLE rag.chunk_translation",
    "ALTER TABLE rag.document DROP COLUMN source_org, DROP COLUMN data_terms",
    "ALTER TABLE ontology.concept ADD COLUMN definition_en text, ADD COLUMN definition_ar text",
    """UPDATE ontology.concept c SET definition_en = d.definition
        FROM ontology.concept_definition d WHERE d.concept_id = c.id AND d.lang = 'en'""",
    """UPDATE ontology.concept c SET definition_ar = d.definition
        FROM ontology.concept_definition d WHERE d.concept_id = c.id AND d.lang = 'ar'""",
    "DROP TABLE ontology.concept_definition",
    "DROP FUNCTION rag.ensure_bm25_index(text)",
    "ALTER TABLE ontology.concept_label DROP CONSTRAINT concept_label_lang_fk",
    "ALTER TABLE ontology.concept_label ADD CONSTRAINT concept_label_lang_check CHECK (lang IN ('en','ar','und'))",
    "ALTER TABLE rag.chunk DROP CONSTRAINT chunk_lang_fk",
    "ALTER TABLE rag.chunk ADD CONSTRAINT chunk_lang_check CHECK (lang IN ('ar','en'))",
    "ALTER TABLE rag.document DROP CONSTRAINT document_lang_fk",
    "UPDATE rag.document SET lang = 'mixed' WHERE lang = 'mul'",
    "ALTER TABLE rag.document ADD CONSTRAINT document_lang_check CHECK (lang IN ('ar','en','mixed'))",
    "DROP TABLE ref.language",
    "DROP SCHEMA ref",
    "DROP EXTENSION pg_trgm",
)

OTHER_LANGUAGE_DEFINITIONS = (
    "SELECT concept_id, lang FROM ontology.concept_definition WHERE lang NOT IN ('en', 'ar') ORDER BY concept_id, lang"
)


def _run(statements: tuple[str, ...]) -> None:
    # Sent without parameters, so psycopg leaves the %I / %L of format() in the function body alone.
    bind = op.get_bind()
    for statement in statements:
        bind.exec_driver_sql(statement, execution_options={"no_parameters": True})


def upgrade() -> None:
    _run(UPGRADE)


def downgrade() -> None:
    rows = op.get_bind().exec_driver_sql(OTHER_LANGUAGE_DEFINITIONS).fetchall()
    if rows:
        found = ", ".join(repr(tuple(row)) for row in rows)
        raise RuntimeError(
            f"cannot downgrade to 0001: definitions in languages 0001 has no column for (concept, language): "
            f"{found}; move or delete them first"
        )
    _run(DOWNGRADE)

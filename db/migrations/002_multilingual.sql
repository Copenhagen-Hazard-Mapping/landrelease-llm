-- Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
-- SPDX-License-Identifier: Apache-2.0

-- =====================================================================
-- Migration 002: language- and country-agnostic schema
-- Applies on top of db/rag_schema.sql. Tables are still empty, so the
-- constraint changes and dropped columns lose no data.
-- Test in a throwaway container first.
-- =====================================================================

\set ON_ERROR_STOP on
BEGIN;

CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE SCHEMA IF NOT EXISTS ref;

-- ---------------------------------------------------------------------
-- 1. Language registry. Adding a language = one INSERT + one function
--    call, no schema change. Languages without a PostgreSQL stemmer
--    use the 'simple' configuration.
-- ---------------------------------------------------------------------
CREATE TABLE ref.language (
    code       text PRIMARY KEY,                 -- BCP 47, e.g. 'en', 'ar', 'uk', 'ps', 'prs'
    name       text NOT NULL,
    script     text,                             -- ISO 15924, e.g. 'Latn', 'Arab', 'Cyrl'
    ts_config  regconfig NOT NULL DEFAULT 'simple',
    active     boolean NOT NULL DEFAULT false
);

INSERT INTO ref.language (code, name, script, ts_config, active) VALUES
    ('en',  'English',                     'Latn', 'english', true),
    ('ar',  'Arabic',                      'Arab', 'arabic',  true),
    ('mul', 'Multiple languages',          NULL,   'simple',  true),
    ('und', 'Undetermined / neutral',      NULL,   'simple',  true);

-- Replace hard-coded language CHECKs with foreign keys.
ALTER TABLE rag.document DROP CONSTRAINT IF EXISTS document_lang_check;
UPDATE rag.document SET lang = 'mul' WHERE lang = 'mixed';
ALTER TABLE rag.document
    ADD CONSTRAINT document_lang_fk FOREIGN KEY (lang) REFERENCES ref.language (code);

ALTER TABLE rag.chunk DROP CONSTRAINT IF EXISTS chunk_lang_check;
ALTER TABLE rag.chunk
    ADD CONSTRAINT chunk_lang_fk FOREIGN KEY (lang) REFERENCES ref.language (code);

ALTER TABLE ontology.concept_label DROP CONSTRAINT IF EXISTS concept_label_lang_check;
ALTER TABLE ontology.concept_label
    ADD CONSTRAINT concept_label_lang_fk FOREIGN KEY (lang) REFERENCES ref.language (code);

-- One BM25 index per language, created from the registry.
CREATE FUNCTION rag.ensure_bm25_index(p_lang text)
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
$$;
-- chunk_bm25_en and chunk_bm25_ar already exist and match this naming.

-- ---------------------------------------------------------------------
-- 2. Ontology definitions per language instead of one column per language.
--    pref_label_en stays as the canonical working label (IMAS language).
-- ---------------------------------------------------------------------
CREATE TABLE ontology.concept_definition (
    concept_id  text NOT NULL REFERENCES ontology.concept
                  ON UPDATE CASCADE ON DELETE CASCADE,
    lang        text NOT NULL REFERENCES ref.language (code),
    definition  text NOT NULL,
    source_url  text,
    PRIMARY KEY (concept_id, lang)
);
ALTER TABLE ontology.concept DROP COLUMN definition_en, DROP COLUMN definition_ar;

-- ---------------------------------------------------------------------
-- 3. Provenance and terms per document (several partners, several countries).
-- ---------------------------------------------------------------------
ALTER TABLE rag.document
    ADD COLUMN source_org  text,     -- organisation that provided the document
    ADD COLUMN data_terms  text;     -- usage terms / sharing agreement reference
CREATE INDEX ON rag.document (source_org);

-- ---------------------------------------------------------------------
-- 4. Translations of chunks (optional pivot language for keyword search).
-- ---------------------------------------------------------------------
CREATE TABLE rag.chunk_translation (
    chunk_id      bigint NOT NULL REFERENCES rag.chunk ON DELETE CASCADE,
    lang          text   NOT NULL REFERENCES ref.language (code),
    content       text   NOT NULL,
    content_norm  text   NOT NULL,
    method        text   NOT NULL,     -- model or service and version
    created_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (chunk_id, lang)
);

-- ---------------------------------------------------------------------
-- 5. Gazetteer: places and their names in any language and script.
--    Country-agnostic; each country is loaded from its own sources.
-- ---------------------------------------------------------------------
CREATE TABLE ref.place (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    country      char(2) NOT NULL,                 -- ISO 3166-1 alpha-2
    place_type   text NOT NULL,                    -- admin_area, settlement, feature
    admin_level  smallint,                         -- 0 country, 1 province, 2 district, ...
    pcode        text UNIQUE,                      -- official place code where available
    parent_id    bigint REFERENCES ref.place,
    geom         geometry(Geometry, 4326),
    source       text NOT NULL,
    source_version text,
    source_id    text
);
CREATE INDEX ON ref.place (country, place_type, admin_level);
CREATE INDEX ON ref.place USING gist (geom);

CREATE TABLE ref.place_name (
    place_id   bigint NOT NULL REFERENCES ref.place ON DELETE CASCADE,
    name       text   NOT NULL,
    name_norm  text   NOT NULL,                    -- normalized per language/script
    lang       text   NOT NULL REFERENCES ref.language (code),
    name_type  text   NOT NULL,                    -- official, alternate, transliteration, historical
    PRIMARY KEY (place_id, name_norm, lang)
);
CREATE INDEX ON ref.place_name USING gin (name_norm gin_trgm_ops);

COMMIT;

-- ---------------------------------------------------------------------
-- Verification: no hard-coded language CHECK may remain.
-- Expected: zero rows.
-- ---------------------------------------------------------------------
SELECT conrelid::regclass AS table_name, conname
FROM pg_constraint
WHERE contype = 'c'
  AND conrelid::regclass::text IN ('rag.document', 'rag.chunk', 'ontology.concept_label')
  AND pg_get_constraintdef(oid) ILIKE '%lang%';

-- Adding a language later, e.g. Ukrainian (no PostgreSQL stemmer -> simple):
--   INSERT INTO ref.language VALUES ('uk', 'Ukrainian', 'Cyrl', 'simple', true);
--   SELECT rag.ensure_bm25_index('uk');

-- =====================================================================
-- landrelease-llm database schema (schemas rag and ontology)
-- Tested with PostgreSQL 18.6, PostGIS 3.6.4, pgvector 0.8.6, pg_textsearch 1.4.0.
-- =====================================================================

CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_textsearch;  -- requires shared_preload_libraries

CREATE SCHEMA IF NOT EXISTS ontology;
CREATE SCHEMA IF NOT EXISTS rag;

-- ---------------------------------------------------------------------
-- 1. Ontology as data (rows, not tables).
--    Concepts come from one or more hierarchical vocabularies (schemes).
--    New trees = new rows, no migration.
-- ---------------------------------------------------------------------
CREATE TABLE ontology.scheme (
    id           text PRIMARY KEY,          -- short slug per vocabulary
    title        text NOT NULL,
    source_file  text,
    version      text
);

CREATE TABLE ontology.concept (
    id             text PRIMARY KEY,        -- assigned once at import, never derived
                                            -- from the label (labels can repeat within a tree)
    scheme_id      text NOT NULL REFERENCES ontology.scheme,
    kind           text NOT NULL CHECK (kind IN
                     ('domain','entity','enum','document','event','process',
                      'geometry','layer','feature_class','item_model','grouping')),
                     -- 'grouping' = organising node without own meaning:
                     -- kept for the tree, never used for tagging
    pref_label_en  text NOT NULL,
    definition_en  text,
    definition_ar  text,
    path           text[] NOT NULL,         -- labels from root to self
    depth          smallint NOT NULL,
    imas_ref       text,
    source_url     text,
    confidence     text,                    -- free text; value set depends on the source
    status         text NOT NULL DEFAULT 'draft'
                     CHECK (status IN ('draft','approved','deprecated')),
    attrs          jsonb NOT NULL DEFAULT '{}',   -- additional per-concept notes
    updated_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON ontology.concept (scheme_id);

-- All names of a concept: preferred label, synonyms, abbreviations,
-- designations, later Arabic labels. One row per name.
CREATE TABLE ontology.concept_label (
    id                 bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    concept_id         text NOT NULL REFERENCES ontology.concept
                         ON UPDATE CASCADE ON DELETE CASCADE,
    label              text NOT NULL,
    label_norm         text NOT NULL,       -- lowercased, '-'/space unified, Arabic normalized
    lang               text NOT NULL CHECK (lang IN ('en','ar','und')),  -- 'und' = language-neutral designations such as model numbers
    label_type         text NOT NULL,       -- pref, synonym, abbreviation, designation, variant
    source_url         text,
    confidence         text,
    use_for_tagging    boolean NOT NULL DEFAULT false,
    use_for_expansion  boolean NOT NULL DEFAULT false,
    UNIQUE (concept_id, label_norm, lang)
);
CREATE INDEX ON ontology.concept_label (label_norm);

-- Names that point to more than one concept: never tag automatically.
CREATE VIEW ontology.ambiguous_label AS
SELECT label_norm,
       count(DISTINCT concept_id)        AS n_concepts,
       array_agg(DISTINCT concept_id)    AS concept_ids
FROM ontology.concept_label
GROUP BY label_norm
HAVING count(DISTINCT concept_id) > 1;

-- Facets (classification attributes) of concepts. Multi-valued
-- source values ('A; B') become several rows.
CREATE TABLE ontology.concept_facet (
    concept_id  text NOT NULL REFERENCES ontology.concept
                  ON UPDATE CASCADE ON DELETE CASCADE,
    facet       text NOT NULL,
    value       text NOT NULL,
    PRIMARY KEY (concept_id, facet, value)
);
CREATE INDEX ON ontology.concept_facet (facet, value);

-- Links between concepts in different vocabularies.
CREATE TABLE ontology.concept_relation (
    subject_id  text NOT NULL REFERENCES ontology.concept ON UPDATE CASCADE ON DELETE CASCADE,
    relation    text NOT NULL CHECK (relation IN ('exactMatch','closeMatch','related')),
    object_id   text NOT NULL REFERENCES ontology.concept ON UPDATE CASCADE ON DELETE CASCADE,
    PRIMARY KEY (subject_id, relation, object_id),
    CHECK (subject_id <> object_id)
);

-- Polyhierarchy: one concept may sit under several parents
-- (e.g. the same concept listed in two vocabularies).
CREATE TABLE ontology.concept_broader (
    concept_id  text NOT NULL REFERENCES ontology.concept ON UPDATE CASCADE ON DELETE CASCADE,
    broader_id  text NOT NULL REFERENCES ontology.concept ON UPDATE CASCADE ON DELETE CASCADE,
    PRIMARY KEY (concept_id, broader_id),
    CHECK (concept_id <> broader_id)
);
CREATE INDEX ON ontology.concept_broader (broader_id);

-- All descendants of a concept, including itself. UNION prevents cycles.
CREATE FUNCTION ontology.descendants(root text)
RETURNS SETOF text LANGUAGE sql STABLE AS $$
    WITH RECURSIVE d(id) AS (
        SELECT root
        UNION
        SELECT cb.concept_id
        FROM ontology.concept_broader cb
        JOIN d ON cb.broader_id = d.id
    )
    SELECT id FROM d;
$$;

-- ---------------------------------------------------------------------
-- 2. Embedding models: several models side by side (BGE-M3 vs Qwen3 eval).
-- ---------------------------------------------------------------------
CREATE TABLE rag.embedding_model (
    id      smallint PRIMARY KEY,
    name    text NOT NULL UNIQUE,
    dims    int  NOT NULL,
    active  boolean NOT NULL DEFAULT false
);
INSERT INTO rag.embedding_model (id, name, dims, active)
VALUES (1, 'BAAI/bge-m3', 1024, true);

-- Concept embeddings (pref label + definition, EN and AR).
-- Small table: exact search is fast enough, no index needed.
CREATE TABLE ontology.concept_embedding (
    concept_id  text NOT NULL REFERENCES ontology.concept ON UPDATE CASCADE ON DELETE CASCADE,
    model_id    smallint NOT NULL REFERENCES rag.embedding_model,
    embedding   vector NOT NULL,
    PRIMARY KEY (concept_id, model_id)
);

-- ---------------------------------------------------------------------
-- 3. Documents: provenance and hard filter metadata.
-- ---------------------------------------------------------------------
CREATE TABLE rag.document (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sha256          text NOT NULL UNIQUE,            -- idempotent ingestion
    source_uri      text NOT NULL,
    title           text,
    doc_type        text REFERENCES ontology.concept ON UPDATE CASCADE,  -- kind = 'document'
    lang            text NOT NULL CHECK (lang IN ('ar','en','mixed')),
    country         char(2),                          -- ISO 3166-1 alpha-2
    doc_date        date,
    sensitivity     text NOT NULL DEFAULT 'internal'
                      CHECK (sensitivity IN ('public','internal','restricted')),
    footprint       geometry(MultiPolygon, 4326),
    parser          text NOT NULL,
    parser_version  text NOT NULL,
    ingested_at     timestamptz NOT NULL DEFAULT now(),
    attrs           jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX ON rag.document (doc_type);
CREATE INDEX ON rag.document (country, doc_date);
CREATE INDEX ON rag.document USING gist (footprint);

-- Loose links to operational entities (hazard areas, tasks, ...).
-- Becomes a real FK once the operational schema exists.
CREATE TABLE rag.document_entity (
    document_id  bigint NOT NULL REFERENCES rag.document ON DELETE CASCADE,
    entity_kind  text   NOT NULL REFERENCES ontology.concept ON UPDATE CASCADE,  -- concept of the linked entity type
    external_id  text   NOT NULL,
    PRIMARY KEY (document_id, entity_kind, external_id)
);

-- ---------------------------------------------------------------------
-- 4. Chunks: retrieval unit and citation source.
-- ---------------------------------------------------------------------
CREATE TABLE rag.chunk (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id   bigint NOT NULL REFERENCES rag.document ON DELETE CASCADE,
    seq           int  NOT NULL,
    lang          text NOT NULL CHECK (lang IN ('ar','en')),
    heading_path  text[],                 -- section hierarchy for citations
    page_from     int,
    page_to       int,
    content       text NOT NULL,          -- original text (shown to LLM and user)
    content_norm  text NOT NULL,          -- normalized (Arabic: alef, diacritics, tatweel)
    context       text,                   -- optional contextual-retrieval prefix
    token_count   int,
    UNIQUE (document_id, seq)
);

-- BM25, one partial index per language. Queries must name the index
-- explicitly via to_bm25query(..., 'index_name').
CREATE INDEX chunk_bm25_en ON rag.chunk USING bm25 (content_norm)
    WITH (text_config = 'english') WHERE lang = 'en';
CREATE INDEX chunk_bm25_ar ON rag.chunk USING bm25 (content_norm)
    WITH (text_config = 'arabic')  WHERE lang = 'ar';   -- check pg_ts_config first

-- Chunk embeddings, one row per (chunk, model).
-- One partial HNSW index per model with a fixed dimension.
CREATE TABLE rag.chunk_embedding (
    chunk_id   bigint   NOT NULL REFERENCES rag.chunk ON DELETE CASCADE,
    model_id   smallint NOT NULL REFERENCES rag.embedding_model,
    embedding  vector   NOT NULL,
    PRIMARY KEY (chunk_id, model_id)
);
CREATE INDEX chunk_embedding_bgem3_hnsw ON rag.chunk_embedding
    USING hnsw ((embedding::vector(1024)) vector_cosine_ops)
    WHERE model_id = 1;

-- Concept tagging. method records how a tag was produced,
-- so tagging quality can be evaluated per method.
CREATE TABLE rag.chunk_concept (
    chunk_id    bigint NOT NULL REFERENCES rag.chunk ON DELETE CASCADE,
    concept_id  text   NOT NULL REFERENCES ontology.concept ON UPDATE CASCADE ON DELETE CASCADE,
    method      text   NOT NULL CHECK (method IN ('lexical','semantic','llm','manual')),
    score       real,
    PRIMARY KEY (chunk_id, concept_id, method)
);
CREATE INDEX ON rag.chunk_concept (concept_id);

-- =====================================================================
-- Example retrieval query (parameters in psycopg style)
--   %(qvec)s      query embedding (BGE-M3)
--   %(q_en)s      English query, expanded with concept labels/abbreviations
--   %(q_ar)s      Arabic query, expanded likewise
--   %(concepts)s  concept IDs detected in the query (text[])
-- The concept list is a soft RRF signal, not a hard filter,
-- so imperfect tagging cannot remove relevant chunks.
-- =====================================================================
-- SET hnsw.iterative_scan = relaxed_order;
--
-- WITH dense AS MATERIALIZED (
--     SELECT e.chunk_id AS id,
--            e.embedding::vector(1024) <=> %(qvec)s::vector(1024) AS dist
--     FROM rag.chunk_embedding e
--     WHERE e.model_id = 1
--     ORDER BY dist LIMIT 50
-- ),
-- bm25_en AS (
--     SELECT id, content_norm <@> to_bm25query(%(q_en)s, 'chunk_bm25_en') AS s
--     FROM rag.chunk WHERE lang = 'en'
--     ORDER BY s LIMIT 50
-- ),
-- bm25_ar AS (
--     SELECT id, content_norm <@> to_bm25query(%(q_ar)s, 'chunk_bm25_ar') AS s
--     FROM rag.chunk WHERE lang = 'ar'
--     ORDER BY s LIMIT 50
-- ),
-- concept_hits AS (
--     SELECT cc.chunk_id AS id, max(cc.score) AS s
--     FROM rag.chunk_concept cc
--     WHERE cc.concept_id IN (
--         SELECT ontology.descendants(c) FROM unnest(%(concepts)s::text[]) AS c)
--     GROUP BY cc.chunk_id
--     ORDER BY s DESC NULLS LAST LIMIT 50
-- ),
-- ranked AS (
--     SELECT id, row_number() OVER (ORDER BY dist)                  AS r FROM dense
--     UNION ALL
--     SELECT id, row_number() OVER (ORDER BY s)                     FROM bm25_en
--     UNION ALL
--     SELECT id, row_number() OVER (ORDER BY s)                     FROM bm25_ar
--     UNION ALL
--     SELECT id, row_number() OVER (ORDER BY s DESC NULLS LAST)     FROM concept_hits
-- )
-- SELECT r.id, sum(1.0 / (60 + r.r)) AS rrf
-- FROM ranked r
-- JOIN rag.chunk c    ON c.id = r.id
-- JOIN rag.document d ON d.id = c.document_id
-- WHERE d.sensitivity IN ('public','internal')
--   -- Filtering after fusion is only safe for non-selective filters.
--   -- Selective filters (country, doc_type, footprint) must be repeated
--   -- inside every CTE, otherwise the top-50 lists run empty.
-- GROUP BY r.id
-- ORDER BY rrf DESC
-- LIMIT 50;

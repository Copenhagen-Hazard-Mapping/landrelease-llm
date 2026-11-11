-- Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
-- SPDX-License-Identifier: Apache-2.0

-- Smoke test for rag_schema.sql. Run ONLY in the test container.
\set ON_ERROR_STOP on
SET search_path = rag, ontology, public;

-- 1. Extensions and text search configs
SELECT extname, extversion FROM pg_extension ORDER BY extname;
SELECT cfgname FROM pg_ts_config WHERE cfgname IN ('arabic', 'english');

-- 2. Minimal ontology
INSERT INTO ontology.scheme (id, title) VALUES ('test', 'Test vocabulary');
INSERT INTO ontology.concept (id, scheme_id, kind, pref_label_en, path, depth)
VALUES ('T-001', 'test', 'entity', 'Parent concept', '{Parent concept}', 1),
       ('T-002', 'test', 'entity', 'Child concept',
        '{Parent concept,Child concept}', 2);
INSERT INTO ontology.concept_broader VALUES ('T-002', 'T-001');
SELECT * FROM ontology.descendants('T-001');

-- 3. One document, two chunks (EN + AR), random embeddings
INSERT INTO rag.document (sha256, source_uri, lang, parser, parser_version)
VALUES ('test-sha', 'test://doc1', 'mul', 'manual', '0');

INSERT INTO rag.chunk (document_id, seq, lang, content, content_norm)
SELECT id, 1, 'en', 'Suspected hazardous area near the irrigation canal.',
       'suspected hazardous area near the irrigation canal.'
FROM rag.document WHERE sha256 = 'test-sha';

INSERT INTO rag.chunk (document_id, seq, lang, content, content_norm)
SELECT id, 2, 'ar', 'منطقة خطرة مشتبه بها قرب قناة الري',
       'منطقه خطره مشتبه بها قرب قناه الري'
FROM rag.document WHERE sha256 = 'test-sha';

INSERT INTO rag.chunk_embedding (chunk_id, model_id, embedding)
SELECT c.id, 1,
       (SELECT array_agg(random())::vector(1024) FROM generate_series(1, 1024))
FROM rag.chunk c;

-- 4. BM25 per language (explicit index names)
SELECT id, content_norm <@> to_bm25query('hazardous area', 'chunk_bm25_en') AS s
FROM rag.chunk WHERE lang = 'en' ORDER BY s LIMIT 5;

SELECT id, content_norm <@> to_bm25query('منطقه خطره', 'chunk_bm25_ar') AS s
FROM rag.chunk WHERE lang = 'ar' ORDER BY s LIMIT 5;

-- 5. Dense search must use the partial HNSW index
SET enable_seqscan = off;
SET hnsw.iterative_scan = relaxed_order;
EXPLAIN
SELECT e.chunk_id,
       e.embedding::vector(1024) <=>
       (SELECT array_agg(random())::vector(1024) FROM generate_series(1, 1024)) AS dist
FROM rag.chunk_embedding e
WHERE e.model_id = 1
ORDER BY dist LIMIT 5;
-- Expected: "Index Scan using chunk_embedding_bgem3_hnsw"

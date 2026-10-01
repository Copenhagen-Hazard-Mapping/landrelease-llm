# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tag the chunks in the development database lexically — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.prose.tag)

Reads `DEV_DATABASE_URL` from `.env` (the URL passes the local guard). Recomputes every chunk's lexical tags
from the labels with `use_for_tagging` and writes only the differences. Shows counts only: what changed, the
taggable labels, the chunks tagged, the tags per scheme, the lexical tags none of whose concept's labels may
tag — which must be 0 (VP.8) — and, for the owner's review of generic labels, every label tagging more than
`REVIEW_ABOVE` chunks, by label ID and concept ID.
"""

import logging
import sys

import psycopg

from landrelease_llm.database import read_env_file, require_dev_url
from landrelease_llm.prose.tagging import METHOD, frequent_labels, tag_chunks

logger = logging.getLogger("landrelease_llm.prose.tag")
REVIEW_ABOVE = 10  # chunks (owner, 2026-10-01)

SUMMARY = """
SELECT (SELECT count(*) FROM ontology.concept_label WHERE use_for_tagging),
       (SELECT count(*) FROM rag.chunk),
       (SELECT count(DISTINCT chunk_id) FROM rag.chunk_concept WHERE method = %(m)s),
       (SELECT count(*) FROM rag.chunk_concept t WHERE method = %(m)s AND NOT EXISTS
          (SELECT 1 FROM ontology.concept_label l WHERE l.concept_id = t.concept_id AND l.use_for_tagging))
"""
PER_SCHEME = """
SELECT c.scheme_id, count(*) FROM rag.chunk_concept t JOIN ontology.concept c ON c.id = t.concept_id
WHERE t.method = %s GROUP BY c.scheme_id ORDER BY c.scheme_id
"""


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    url = require_dev_url(read_env_file())
    with psycopg.connect(url, connect_timeout=5) as conn:
        counts = tag_chunks(conn)
        labels, chunks, tagged, untaggable = conn.execute(SUMMARY, {"m": METHOD}).fetchone()
        schemes = conn.execute(PER_SCHEME, [METHOD]).fetchall()
        frequent = frequent_labels(conn, REVIEW_ABOVE)
    logger.info("%s", counts)
    logger.info(
        "taggable labels %d; chunks %d, tagged %d; tags without a taggable label %d", labels, chunks, tagged, untaggable
    )
    for scheme, count in schemes:
        logger.info("  %s: %d tags", scheme, count)
    logger.info("labels tagging more than %d chunks: %d", REVIEW_ABOVE, len(frequent))
    for label_id, concept, chunks in frequent:
        logger.info("  label %d, %s: %d chunks", label_id, concept, chunks)
    return 0


if __name__ == "__main__":
    sys.exit(main())

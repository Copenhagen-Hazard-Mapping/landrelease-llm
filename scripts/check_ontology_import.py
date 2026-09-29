# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Counts after the ontology import, and the VP.3 check — read-only, run by the owner.

    (cd landrelease-llm && .venv/bin/python scripts/check_ontology_import.py)

Reads the development database (`DEV_DATABASE_URL`, guarded: loopback, port 5433) in a read-only
transaction that is rolled back, and the newest report in `ONTOLOGY_REPORT_DIR`. Prints counts only —
per scheme, kind and status; labels per scheme, pref or synonym, and how many may tag; each scheme's
file and the length of its checksum; facets, definitions, broader links, roles — and, for VP.3, how
the labels the report lists as not taggable stand in the database. No label or other content is
printed. Exit 0 when VP.3 holds (none of them taggable, none missing), 1 otherwise.
"""

import json
import sys

import psycopg

from landrelease_llm.database import read_env_file, require_dev_url
from landrelease_llm.ontology.report import excluded_flag_counts, report_dir

COUNTS = {
    "concepts (scheme, kind, status, count)": "SELECT scheme_id, kind, status, count(*) FROM ontology.concept "
    "GROUP BY 1, 2, 3 ORDER BY 1, 2, 3",
    "labels (scheme, pref or synonym, count, taggable)": "SELECT c.scheme_id, "
    "CASE WHEN l.label_type = 'pref' THEN 'pref' ELSE 'synonym' END, count(*), "
    "count(*) FILTER (WHERE l.use_for_tagging) FROM ontology.concept_label l "
    "JOIN ontology.concept c ON c.id = l.concept_id GROUP BY 1, 2 ORDER BY 1, 2",
    "schemes (id, source file, checksum length)": "SELECT id, source_file, length(version) FROM ontology.scheme "
    "ORDER BY id",
    "other rows (table, count)": "SELECT 'concept_facet', count(*) FROM ontology.concept_facet "
    "UNION ALL SELECT 'concept_definition', count(*) FROM ontology.concept_definition "
    "UNION ALL SELECT 'concept_broader', count(*) FROM ontology.concept_broader "
    "UNION ALL SELECT 'concept_role', count(*) FROM rag.concept_role",
}
FLAGS = "SELECT concept_id, label, use_for_tagging FROM ontology.concept_label"


def main() -> int:
    env = read_env_file()
    url = require_dev_url(env)
    newest = max(report_dir(env).glob("ontology-import-*.json"))
    excluded = json.loads(newest.read_text(encoding="utf-8"))["excluded_labels"]
    with psycopg.connect(url, connect_timeout=5) as conn:
        conn.read_only = True
        try:
            for title, query in COUNTS.items():
                print(title)
                for row in conn.execute(query):
                    print("  " + " | ".join(str(value) for value in row))
            flags = {(concept_id, label): flag for concept_id, label, flag in conn.execute(FLAGS)}
        finally:
            conn.rollback()
    vp3 = excluded_flag_counts(excluded, flags)
    print(f"VP.3, report {newest.name}: {vp3}")
    return 0 if vp3["true"] == 0 and vp3["missing"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Import CHM's ontology workbooks into the development database and write the report — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.ontology)

Reads `ONTOLOGY_DIR`, `ONTOLOGY_REPORT_DIR` and `DEV_DATABASE_URL` from `.env`; the URL passes the
local guard (loopback, port 5433, `landrelease_llm_dev` or `*_test`), and the report directory must
lie outside the repository. Import and tagging run in one transaction. A row that cannot be read
without guessing stops the import before anything is written. The terminal shows counts and the
report's path only; CHM's labels go to the report file.
"""

import logging
import sys
from datetime import UTC, datetime

import psycopg

from landrelease_llm.database import read_env_file, require_dev_url
from landrelease_llm.ontology.importer import import_ontology, load_ontology
from landrelease_llm.ontology.report import report_dir, write_report
from landrelease_llm.ontology.rules import load_allowlist, load_rules
from landrelease_llm.ontology.tagging import apply_tagging
from landrelease_llm.ontology.workbook import ontology_dir

logger = logging.getLogger("landrelease_llm.ontology")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    env = read_env_file()
    url, reports = require_dev_url(env), report_dir(env)
    rules, exceptions = load_rules()
    allowlist = load_allowlist()
    ontology = load_ontology(ontology_dir(env), rules, exceptions)
    with psycopg.connect(url, connect_timeout=5) as conn, conn.transaction():
        counts = import_ontology(conn, ontology)
        schemes = [scheme.id for scheme in ontology.schemes]
        tagging = apply_tagging(conn, schemes, allowlist, rules["tagging"]["min_length"])
    report = {
        "counts": {**counts, "tagging_flags_updated": tagging.updated},
        "skipped_rows": ontology.skipped,
        "issues": ontology.issues,
        "excluded_labels": tagging.excluded,
        "allowlist_issues": tagging.allowlist_issues,
    }
    path = write_report(reports, report, datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    for name, count in report["counts"].items():
        logger.info("%s: %d", name, count)
    logger.info(
        "skipped rows: %d; issues: %d; labels not taggable: %d; allowlist issues: %d",
        ontology.skipped,
        len(ontology.issues),
        len(tagging.excluded),
        len(tagging.allowlist_issues),
    )
    logger.info("report: %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

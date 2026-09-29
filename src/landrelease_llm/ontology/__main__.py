# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Import CHM's ontology workbooks into the development database — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.ontology)

Reads `ONTOLOGY_DIR` and `DEV_DATABASE_URL` from `.env`; the URL passes the local guard (loopback,
port 5433, `landrelease_llm_dev` or `*_test`). Logs what changed per table, the rows skipped and
every issue. A row that cannot be read without guessing stops the import before anything is
written. The report file comes with P2 group 3.
"""

import logging
import sys

import psycopg

from landrelease_llm.database import read_env_file, require_dev_url
from landrelease_llm.ontology.importer import import_ontology, load_ontology
from landrelease_llm.ontology.rules import load_rules
from landrelease_llm.ontology.workbook import ontology_dir

logger = logging.getLogger("landrelease_llm.ontology")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    env = read_env_file()
    url = require_dev_url(env)
    rules, exceptions = load_rules()
    ontology = load_ontology(ontology_dir(env), rules, exceptions)
    with psycopg.connect(url, connect_timeout=5) as conn:
        counts = import_ontology(conn, ontology)
    for name, count in counts.items():
        logger.info("%s: %d", name, count)
    logger.info("rows without a level, skipped: %d", ontology.skipped)
    for issue in ontology.issues:
        logger.info("issue: %s", issue)
    return 0


if __name__ == "__main__":
    sys.exit(main())

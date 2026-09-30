# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Write candidate names from the REMOVED report into the names file for review — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.prose.find_names)

Reads `DOCUMENTS_DIR` and `MASK_NAMES_FILE` from `.env`, and the report's file name and the candidate
patterns from `rules/masking.json`. Writes the candidates one per line; refuses if the names file already
exists. Shows only the number of candidates and the file's path — never a name. The owner then opens the
file, removes wrong entries and adds missing ones.
"""

import logging
import sys

from landrelease_llm.database import read_env_file
from landrelease_llm.prose.masking import find_candidates, load_masking_rules, names_file, write_candidates
from landrelease_llm.prose.reader import documents_dir, read_pdf


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    env = read_env_file()
    rules = load_masking_rules()
    path = names_file(env)
    document = read_pdf(documents_dir(env) / rules["document"])
    write_candidates(path, find_candidates(document.text, rules["candidate_patterns"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Write candidate names from the REMOVED report into the names file for review — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.prose.find_names)

Reads `DOCUMENTS_DIR` and `MASK_NAMES_FILE` from `.env`, and the report's file name and the candidate patterns from
`masking.json` (private: `PRIVATE_RULES_DIR`). Writes the candidates one per line; refuses if the names file already
exists. Shows only the number of candidates and the file's path — never a name. The owner then opens the file, removes
wrong entries and adds missing ones.
"""

import logging
import sys

from landrelease_llm.database import read_env_file
from landrelease_llm.prose.markers import load_marker_exceptions, read_source
from landrelease_llm.prose.masking import find_candidates, load_masking_rules, names_file, write_candidates
from landrelease_llm.prose.reader import documents_dir, load_joined_words
from landrelease_llm.prose.store import load_document_rules


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    env = read_env_file()
    rules = load_masking_rules()
    path = names_file(env)
    meta = next(m for m in load_document_rules() if m["file"] == rules["document"])
    exceptions = load_marker_exceptions().get(meta["file"], [])
    document, _ = read_source(documents_dir(env) / meta["file"], meta["chunking"], load_joined_words(), exceptions)
    write_candidates(path, find_candidates(document.text, rules["candidate_patterns"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

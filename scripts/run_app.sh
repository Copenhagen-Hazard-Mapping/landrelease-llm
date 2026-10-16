#!/usr/bin/env bash
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0
#
# Starts the two-page app (P5b, Gate 1 package D, owner, 2026-10-15): Ask, the answer interface, and Extraction,
# the runs in EXTRACT_OUTPUT_DIR. From any directory:
#
#     landrelease-llm/scripts/run_app.sh [streamlit options]
#
# As scripts/run_ui.sh: sets LANDRELEASE_CODE_REVISION from `git rev-parse --short HEAD`, with "-dirty" appended
# when `git status --porcelain` lists anything; sets HF_HUB_OFFLINE=1 unless it is already set; and starts
# Streamlit from the repository root, so it reads the repository's .streamlit/config.toml (127.0.0.1, headless,
# usage statistics off). Without a revision from git nothing starts. The Ask page offers the local model, the
# default, and Mistral when the key is exported (`with_mistral landrelease-llm/scripts/run_app.sh`), as run_ui.sh.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

revision="$(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain)" ]; then
    revision="${revision}-dirty"
fi
export LANDRELEASE_CODE_REVISION="$revision"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

exec .venv/bin/python -m streamlit run src/landrelease_llm/ui/entry.py "$@"

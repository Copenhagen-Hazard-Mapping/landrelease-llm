#!/usr/bin/env bash
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0
#
# Starts the answer interface (owner, 2026-10-12), from any directory:
#
#     landrelease-llm/scripts/run_ui.sh [streamlit options]
#
# Sets LANDRELEASE_CODE_REVISION from `git rev-parse --short HEAD`, with "-dirty" appended when
# `git status --porcelain` lists anything; sets HF_HUB_OFFLINE=1 unless it is already set (F3); and starts
# Streamlit from the repository root, so it reads the repository's .streamlit/config.toml (127.0.0.1, headless,
# usage statistics off). Without a revision from git nothing starts.
#
# The model (M-11, owner, 2026-11-13): Gemma 4 26B A4B, served by Ollama on 127.0.0.1 with the model pinned in
# answer/rules/answer.json, the only entry there. An external model is offered only if the operator adds its entry and
# sets LLM_BASE_URL and LLM_MODEL in .env; its key, MISTRAL_API_KEY, comes from the calling shell only:
#
#     with_mistral landrelease-llm/scripts/run_ui.sh
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

revision="$(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain)" ]; then
    revision="${revision}-dirty"
fi
export LANDRELEASE_CODE_REVISION="$revision"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

exec .venv/bin/python -m streamlit run src/landrelease_llm/ui/app.py "$@"

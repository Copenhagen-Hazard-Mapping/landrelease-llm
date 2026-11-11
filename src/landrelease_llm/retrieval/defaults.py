# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The committed retrieval defaults, `rules/retrieval.json` (owner, Q1, Q2 and Q4, 2026-10-05).

Fixed and documented: no code in P4 changes them from evaluation results; every run records the values it used. The
embedding model's name and revision stay with the prose rules (`documents.json`, private: `PRIVATE_RULES_DIR`).
"""

import json
from importlib import resources
from typing import Any


def load_defaults() -> dict[str, Any]:
    """The defaults every retrieval and evaluation run uses and records."""
    raw = resources.files("landrelease_llm.retrieval").joinpath("rules", "retrieval.json").read_text(encoding="utf-8")
    return json.loads(raw)

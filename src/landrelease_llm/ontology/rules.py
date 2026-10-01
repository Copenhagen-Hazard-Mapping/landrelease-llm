# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The owner's rules for reading CHM's ontology workbooks, as committed files in `rules/`.

`ontology.json` says what each workbook and sheet means: schemes, kinds, grouping nodes, columns,
language, the minimum length of a taggable label. `exceptions.json` lists rows the workbooks get
wrong, identified by their content, never by row number. `allowlist.json` names short labels that
may tag anyway, each with the one concept it tags. All are the owner's, decided 2026-09-29; the
code holds none of their values. `denylist.json` names labels that must never tag the one concept
each entry names, and beats the allowlist (owner, 2026-10-01).
"""

import json
from importlib import resources
from typing import Any

RULES_PACKAGE = "landrelease_llm.ontology"


def _load(name: str) -> Any:
    return json.loads(resources.files(RULES_PACKAGE).joinpath("rules", name).read_text(encoding="utf-8"))


def load_rules() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The rules and the exceptions."""
    return _load("ontology.json"), _load("exceptions.json")


def load_allowlist() -> list[dict[str, str]]:
    """The owner's allowlist: short labels that may tag, each for the one concept it names."""
    return _load("allowlist.json")


def load_denylist() -> list[dict[str, str]]:
    """The owner's denylist: labels that must never tag the one concept each entry names."""
    return _load("denylist.json")

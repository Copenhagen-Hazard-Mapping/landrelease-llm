# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The owner's rules for reading CHM's ontology workbooks, as committed files in `rules/`.

`ontology.json` says what each workbook and sheet means: schemes, kinds, grouping nodes, columns,
language. `exceptions.json` lists rows the workbooks get wrong, identified by their content, never
by row number. Both are the owner's, decided 2026-09-29; the code holds none of their values.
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

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Check, read-only, that the private rules load exactly the values the tracked rules files gave before they moved
out of the repository (M-12, M-13; rule 9 of the security fixes). Run by the owner.

    (cd landrelease-llm && .venv/bin/python scripts/check_private_rules.py)

Reads `PRIVATE_RULES_DIR` as the code does (the process environment, then `.env`). Each loader's result is
serialised with sorted keys and hashed; the hash is compared with the one taken from the tracked files on
2026-11-11, before the move (`exceptions.json` on the same day, before it followed). Prints one line per file,
`equal` or `differs`, and never a value. Exit 0 only when all eight are equal.
"""

import hashlib
import json
import sys
from collections.abc import Callable
from typing import Any

from landrelease_llm.extraction.client import load_extraction_rules
from landrelease_llm.ontology.rules import load_allowlist, load_denylist, load_rules
from landrelease_llm.private_rules import load_private
from landrelease_llm.prose.markers import load_marker_exceptions
from landrelease_llm.prose.masking import load_masking_rules

#: SHA-256 of each loader's result, keys sorted, from the tracked files before the move.
PINNED = {
    "extraction": "e9680dcf191781d973663f8a0c351f95e9c1e5d32fff51e224d709b2877eee2f",
    "ontology": "25808a1ecfcdf410e9a3653148ccec527a042726d90f6294b22bb3db6f4faaf7",
    "exceptions": "723964f9a212dc2d924dc33927f96fe7b35a90bfacbdbf8e3c91d86c816f81e7",
    "allowlist": "7034c9b699cdf6f758c821a343fa1bd28b33fd6aa47ffa5df26935b2b945c611",
    "denylist": "0f0b9f83a681294961e3c0df176b57353ce330aa0638fa95b9ed39ae9a089b85",
    "documents": "686e392c9158d413c98dbb6031df72a980e65434a76cfdb8342e19bb346cdb4e",
    "marker_exceptions": "6d4a2aee585f99b5ac2479ecf15f3c106e731576c46b82360ac258b60cb6a392",
    "masking": "f524d702b6aac0e1e5d76bfc7e1feb1738b3c68070754fdda89c9ebf7d26f8fc",
}
LOADERS: dict[str, Callable[[], Any]] = {
    "extraction": load_extraction_rules,
    "ontology": lambda: load_rules()[0],
    "exceptions": lambda: load_rules()[1],
    "allowlist": load_allowlist,
    "denylist": load_denylist,
    "documents": lambda: load_private("documents.json"),
    "marker_exceptions": load_marker_exceptions,
    "masking": load_masking_rules,
}


def digest(value: Any) -> str:
    """The SHA-256 of `value` as JSON with sorted keys, as the pins were taken."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def main() -> int:
    equal = {name: digest(load()) == PINNED[name] for name, load in LOADERS.items()}
    for name, same in equal.items():
        print(f"{name}: {'equal' if same else 'differs'}")
    print(f"{sum(equal.values())} of {len(equal)} equal to the tracked rules before the move")
    return 0 if all(equal.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

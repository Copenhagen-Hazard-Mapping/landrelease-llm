# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The owner's private rules (M-12, M-13; owner, D7, 2026-11-10): the files that define the corpus or hold
third-party fragments, read from the folder `PRIVATE_RULES_DIR` names, outside the repository.

- `extraction.json`: the AOAV field mapping, the mine stratum's rule and expected size, the country and the province
  aliases. `merged` lays it over the tracked `extraction/rules/extraction.json`; a key in both is refused.
- `ontology.json`, `exceptions.json`, `allowlist.json`, `denylist.json`: how CHM's workbooks are read, the rows
  they get wrong, and the tagging lists.
- `documents.json`, `marker_exceptions.json`, `masking.json`: the corpus, its note markers and its masking.

`PRIVATE_RULES_DIR` comes from the process environment, else from `.env`. The folder is refused inside the
repository, so the files cannot be committed by mistake. `private_rules.example/` in the repository shows each
file's schema with placeholder values. `commit_hash` keeps a pinned revision a full commit hash, since the file
that pins it is no longer public.

What this module does not do: it does not validate a file's content beyond the size cap and the pins; each loader
reads what it needs, as before.
"""

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from landrelease_llm import limits
from landrelease_llm.database import ConfigError, read_env_file

PRIVATE_RULES_KEY = "PRIVATE_RULES_DIR"
REPOSITORY = Path(__file__).resolve().parents[2]
COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


def private_rules_dir() -> Path:
    """The folder `PRIVATE_RULES_DIR` names: the process environment first, then `.env`. Refused when unset, when it
    names no directory, or when it lies inside the repository; the message names the key, never the path."""
    value = os.environ.get(PRIVATE_RULES_KEY) or read_env_file().get(PRIVATE_RULES_KEY)
    if not value:
        raise ConfigError(f"{PRIVATE_RULES_KEY} is not set; set it in .env, see .env.example")
    folder = Path(value).expanduser().resolve()
    if folder.is_relative_to(REPOSITORY):
        raise ConfigError(f"{PRIVATE_RULES_KEY} lies inside the repository; the private rules stay outside it")
    if not folder.is_dir():
        raise ConfigError(f"{PRIVATE_RULES_KEY} names no directory")
    return folder


def load_private(name: str) -> Any:
    """The JSON file `name` of the private rules folder, within the JSON size cap."""
    path = private_rules_dir() / name
    if not path.is_file():
        raise ConfigError(f"{name} is not in {PRIVATE_RULES_KEY}")
    limits.refuse_large(path, limits.JSON_MAX_BYTES)
    return json.loads(path.read_text(encoding="utf-8"))


def merged(tracked: Mapping[str, Any], private: Mapping[str, Any], where: str = "") -> dict[str, Any]:
    """`tracked` with `private` laid over it, objects merged key by key; a value in both is refused, naming its
    dotted key."""
    result = dict(tracked)
    for key, value in private.items():
        name = f"{where}{key}"
        if key not in result:
            result[key] = value
        elif isinstance(result[key], Mapping) and isinstance(value, Mapping):
            result[key] = merged(result[key], value, f"{name}.")
        else:
            raise ConfigError(f"{name} is in both the tracked and the private extraction rules")
    return result


def commit_hash(rules: Mapping[str, Any], key: str, name: str) -> str:
    """`rules[key]`, refused unless it is a full 40-character lower-case hex commit hash; `name` is the dotted key
    the refusal names. The value is never shown."""
    value = rules.get(key)
    if not isinstance(value, str) or not COMMIT_HASH.fullmatch(value):
        raise ConfigError(f"documents.json: {name} must be a full 40-character lower-case commit hash")
    return value

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The extraction's inputs and output directory, each a key in `.env` (P5b). Source files stay outside the
repository; the output directory is refused inside it, as `PROSE_REPORT_DIR` is, because outputs hold quotes.
"""

from collections.abc import Mapping
from pathlib import Path

from landrelease_llm.database import ENV_FILE, ConfigError

CORPUS_KEY = "EXTRACT_CORPUS_FILE"
ONTOLOGY_DIR_KEY = "EXTRACT_ONTOLOGY_DIR"
CONCEPTS_KEY = "EXTRACT_CONCEPTS_FILE"
CROSSWALK_KEY = "EXTRACT_CROSSWALK_FILE"
ADM1_KEY = "GAZETTEER_ADM1_FILE"
ADM2_KEY = "GAZETTEER_ADM2_FILE"
DISTRICTS_KEY = "GAZETTEER_DISTRICTS_FILE"
OUTPUT_DIR_KEY = "EXTRACT_OUTPUT_DIR"
REPOSITORY = ENV_FILE.parent


def optional_path(env: Mapping[str, str], key: str) -> Path | None:
    """The path `.env` gives for `key`, None when the key is absent."""
    value = env.get(key)
    return Path(value).expanduser() if value else None


def required_path(env: Mapping[str, str], key: str) -> Path:
    """The path `.env` gives for `key`; refused when the key is absent."""
    path = optional_path(env, key)
    if path is None:
        raise ConfigError(f"{key} is not set in .env; name the file or directory outside the repository")
    return path


def output_dir(env: Mapping[str, str]) -> Path:
    """The run directories' parent from `.env`; refused if absent or inside the repository."""
    directory = required_path(env, OUTPUT_DIR_KEY)
    if directory.resolve().is_relative_to(REPOSITORY.resolve()):
        raise ConfigError(f"{OUTPUT_DIR_KEY} {directory} is inside the repository; outputs quote the records")
    return directory

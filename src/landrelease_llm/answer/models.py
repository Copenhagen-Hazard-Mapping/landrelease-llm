# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The models the Ask page and `ask --answer` offer (Gate 1 package F, owner, 2026-10-16), from
`answer/rules/answer.json`'s `models` block, the default named by `default_model`.

Local models only (CHM item 11a, 2026-11-16): every entry is a model served by Ollama on loopback. An entry with
another client, or whose base URL is not loopback, is refused when the rules load, before any request, so nothing can
be sent to an external API.

Each model has its own documents: an explicit `sensitivity` list. Loading refuses a list outside retrieval's own
(`retrieval/rules/retrieval.json`); `answer.prepare_with` checks the sources against it once more.

Pure functions: no Streamlit, no request.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from landrelease_llm.answer.ollama import keep_alive_s, ollama_settings
from landrelease_llm.database import ConfigError
from landrelease_llm.extraction.client import local_base_url

OLLAMA = "ollama"
CLIENTS = (OLLAMA,)
#: The provider an answer is recorded with (`rag.answer.provider`).
LOCAL_PROVIDER = "local"


@dataclass(frozen=True)
class ModelChoice:
    """One entry of the `models` block; `entry` is the entry as written."""

    key: str
    label: str
    client: str
    sensitivity: tuple[str, ...]
    entry: Mapping[str, Any]


def _choice(key: str, entry: Mapping[str, Any], defaults: Mapping[str, Any]) -> ModelChoice:
    client = entry.get("client")
    if client not in CLIENTS:
        raise ConfigError(f"model '{key}': client '{client}' is not one of {list(CLIENTS)}")
    sensitivity = tuple(entry["sensitivity"])
    outside = sorted(set(sensitivity) - set(defaults["sensitivity"]))
    if outside:
        raise ConfigError(f"model '{key}': sensitivity {outside} is outside retrieval's {defaults['sensitivity']}")
    _check_local(key, entry)
    return ModelChoice(key, entry["label"], client, sensitivity, entry)


def _check_local(key: str, entry: Mapping[str, Any]) -> None:
    """A local entry gives settings, a loopback base URL and a readable `keep_alive`."""
    try:
        settings = ollama_settings(entry)
    except (KeyError, TypeError, ValueError) as error:
        malformed = f"model '{key}': the local entry is incomplete or malformed ({type(error).__name__})"
        raise ConfigError(malformed) from error
    try:
        local_base_url(settings.base_url)
    except ConfigError as error:
        host = urlsplit(settings.base_url).hostname  # the host only: a URL can carry a password (M-18)
        raise ConfigError(f"model '{key}': base URL host '{host}' is not loopback; only local models") from error
    keep_alive_s(settings.keep_alive)


def model_choices(rules: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, ModelChoice]:
    """The models offered, in the rules' order; refused if an entry or `default_model` does not check."""
    choices = {key: _choice(key, entry, defaults) for key, entry in rules["models"].items()}
    if rules.get("default_model") not in choices:
        raise ConfigError(f"default_model '{rules.get('default_model')}' is not one of {sorted(choices)}")
    return choices

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The models the Ask page offers (Gate 1 package F, owner, 2026-10-16), from `answer/rules/answer.json`'s `models`
block, the default named by `default_model`. The committed block holds only the local model served by Ollama (M-11,
owner, 2026-11-13); an operator may add a Mistral entry, which this module still checks and serves.

Each model has its own documents: an explicit `sensitivity` list. Loading refuses a list outside retrieval's own
(`retrieval/rules/retrieval.json`), and for the API model a list outside `external_sensitivity`, so an internal
document can never be sent to the API by a mistaken entry; `answer.prepare_with` checks the sources once more.

The Mistral choice takes its model, base URL and key from the environment as `ask --answer` does
(`llm.ChatSettings.from_environment`), and is refused unless the base URL is the Mistral API (R3). Its label is the
rules' label while the model is the labelled one, otherwise it names the model in use (R2).

Pure functions: no Streamlit, no request.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from landrelease_llm.answer.llm import LOCAL, MISTRAL, ChatSettings, Provider, without_userinfo
from landrelease_llm.answer.ollama import keep_alive_s, ollama_settings
from landrelease_llm.database import ConfigError

OLLAMA = "ollama"
OPENAI_COMPATIBLE = "openai_compatible"
PROVIDER_OF = {OLLAMA: LOCAL, OPENAI_COMPATIBLE: MISTRAL}
NO_MODEL_LABEL = "Mistral (API)"


@dataclass(frozen=True)
class ModelChoice:
    """One entry of the `models` block; `entry` is the entry as written."""

    key: str
    label: str
    client: str
    sensitivity: tuple[str, ...]
    entry: Mapping[str, Any]

    @property
    def provider(self) -> Provider:
        return PROVIDER_OF[self.client]


def _choice(key: str, entry: Mapping[str, Any], defaults: Mapping[str, Any], rules: Mapping[str, Any]) -> ModelChoice:
    client = entry.get("client")
    if client not in PROVIDER_OF:
        raise ConfigError(f"model '{key}': client '{client}' is not one of {sorted(PROVIDER_OF)}")
    sensitivity = tuple(entry["sensitivity"])
    outside = sorted(set(sensitivity) - set(defaults["sensitivity"]))
    if outside:
        raise ConfigError(f"model '{key}': sensitivity {outside} is outside retrieval's {defaults['sensitivity']}")
    external = sorted(set(sensitivity) - set(rules["external_sensitivity"]))
    if PROVIDER_OF[client].external and external:
        raise ConfigError(f"model '{key}': an external provider may not be sent {external}")
    if client == OLLAMA:
        _check_local(key, entry)
    return ModelChoice(key, entry["label"], client, sensitivity, entry)


def _check_local(key: str, entry: Mapping[str, Any]) -> None:
    """A local entry gives settings and a readable `keep_alive`."""
    try:
        settings = ollama_settings(entry)
    except (KeyError, TypeError, ValueError) as error:
        malformed = f"model '{key}': the local entry is incomplete or malformed ({type(error).__name__})"
        raise ConfigError(malformed) from error
    keep_alive_s(settings.keep_alive)


def model_choices(rules: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, ModelChoice]:
    """The models offered, in the rules' order; refused if an entry or `default_model` does not check."""
    choices = {key: _choice(key, entry, defaults, rules) for key, entry in rules["models"].items()}
    if rules.get("default_model") not in choices:
        raise ConfigError(f"default_model '{rules.get('default_model')}' is not one of {sorted(choices)}")
    return choices


def mistral_label(choice: ModelChoice, model: str | None) -> str:
    """The rules' label while `model` is the labelled one; otherwise one naming `model` (R2)."""
    if model == choice.entry.get("labelled_model"):
        return choice.label
    return f"Mistral {model} (API)" if model else NO_MODEL_LABEL


def mistral_settings(environ: Mapping[str, str], env_file: Path | None = None) -> ChatSettings:
    """The Mistral choice's settings from the environment and `env_file` (default `.env`); refused unless the base URL
    is the Mistral API (R3)."""
    settings = ChatSettings.from_environment(environ, env_file)
    if settings.provider != MISTRAL:
        shown = without_userinfo(settings.base_url)
        raise ConfigError(f"LLM_BASE_URL '{shown}' is not the Mistral API; the Mistral choice uses only it")
    return settings

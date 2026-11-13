# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The models the Ask page offers, `answer/models.py` (Gate 1 package F; VL.2, VL.3, VL.12): the committed choices,
the load checks, the Mistral label (R2) and the Mistral base URL (R3).

No network, no model; the `.env` read is a file under `tmp_path`.
"""

from pathlib import Path
from typing import Any

import pytest

from landrelease_llm.answer import models
from landrelease_llm.answer.llm import LOCAL, MISTRAL
from landrelease_llm.answer.prompt import load_answer_rules
from landrelease_llm.database import ConfigError
from landrelease_llm.retrieval.defaults import load_defaults

DEFAULTS = {"sensitivity": ["public", "internal"]}
MISTRAL_ENV = {"LLM_BASE_URL": "https://api.mistral.ai/v1", "LLM_MODEL": "m-2506", "MISTRAL_API_KEY": "sk-FAKE-models"}


def _rules(**entries: dict[str, Any]) -> dict[str, Any]:
    local = load_answer_rules()["models"]["gemma-local"] | {"label": "Local"}
    api = {"label": "API", "client": "openai_compatible", "sensitivity": ["public"], "labelled_model": "m-1"}
    return {
        "external_sensitivity": ["public"],
        "default_model": "local",
        "models": {"local": local, "api": api} | entries,
    }


def test_the_committed_rules_offer_only_the_local_model() -> None:
    """Owner, 2026-11-13 (M-11): no document passage goes to an external API unless the operator adds an entry."""
    choices = models.model_choices(load_answer_rules(), load_defaults())
    assert load_answer_rules()["default_model"] == "gemma-local"
    expected = [("gemma-local", "Gemma 4 26B A4B (local)", LOCAL)]
    assert [(c.key, c.label, c.provider) for c in choices.values()] == expected
    assert choices["gemma-local"].sensitivity == ("public", "internal")
    assert not any(choice.provider.external for choice in choices.values())


def test_an_external_entry_the_operator_adds_is_offered_with_public_documents_only() -> None:
    api = {"label": "Mistral Large 4 (API)", "client": "openai_compatible", "sensitivity": ["public"]}
    rules = load_answer_rules() | {"models": load_answer_rules()["models"] | {"mistral-api": api}}
    choices = models.model_choices(rules, load_defaults())
    assert (choices["mistral-api"].provider, choices["mistral-api"].sensitivity) == (MISTRAL, ("public",))


def test_a_sensitivity_outside_retrieval_is_refused() -> None:
    rules = _rules(local=_rules()["models"]["local"] | {"sensitivity": ["public", "restricted"]})
    with pytest.raises(ConfigError, match="restricted"):
        models.model_choices(rules, DEFAULTS)


def test_an_external_model_may_not_be_given_internal_documents() -> None:
    rules = _rules(api={"label": "API", "client": "openai_compatible", "sensitivity": ["public", "internal"]})
    with pytest.raises(ConfigError, match="external provider may not be sent \\['internal'\\]"):
        models.model_choices(rules, DEFAULTS)


def test_an_unknown_client_and_a_default_that_is_not_offered_are_refused() -> None:
    with pytest.raises(ConfigError, match="client 'vllm'"):
        models.model_choices(_rules(local={"label": "L", "client": "vllm", "sensitivity": ["public"]}), DEFAULTS)
    with pytest.raises(ConfigError, match="default_model 'gone'"):
        models.model_choices(_rules() | {"default_model": "gone"}, DEFAULTS)


def test_the_mistral_label_is_the_rules_label_only_for_the_labelled_model() -> None:
    api = models.model_choices(_rules(), DEFAULTS)["api"]
    assert models.mistral_label(api, "m-1") == "API"
    assert models.mistral_label(api, "mistral-large-2512") == "Mistral mistral-large-2512 (API)"
    assert models.mistral_label(api, None) == "Mistral (API)"


def test_the_mistral_settings_come_from_the_environment(tmp_path: Path) -> None:
    settings = models.mistral_settings(MISTRAL_ENV, tmp_path / ".env")
    assert (settings.provider, settings.model) == (MISTRAL, "m-2506")


def test_the_mistral_choice_is_refused_unless_its_base_url_is_the_mistral_api(tmp_path: Path) -> None:
    environ = MISTRAL_ENV | {"LLM_BASE_URL": "http://127.0.0.1:11434/v1"}
    with pytest.raises(ConfigError, match="is not the Mistral API"):
        models.mistral_settings(environ, tmp_path / ".env")


def test_the_mistral_choice_without_the_key_is_refused(tmp_path: Path) -> None:
    environ = {key: value for key, value in MISTRAL_ENV.items() if key != "MISTRAL_API_KEY"}
    with pytest.raises(ConfigError, match="MISTRAL_API_KEY"):
        models.mistral_settings(environ, tmp_path / ".env")


@pytest.mark.parametrize(
    ("change", "error"), [({"keep_alive": "forever"}, "keep_alive 'forever'"), ({"num_predict": "many"}, "ValueError")]
)
def test_a_local_entry_that_gives_no_settings_is_refused_on_loading(change: dict[str, Any], error: str) -> None:
    local = _rules()["models"]["local"] | change
    with pytest.raises(ConfigError, match=error):
        models.model_choices(_rules(local=local), DEFAULTS)


def test_a_local_entry_without_its_timeouts_is_refused_on_loading() -> None:
    local = {k: v for k, v in _rules()["models"]["local"].items() if k != "timeouts_s"}
    with pytest.raises(ConfigError, match="incomplete or malformed \\(KeyError\\)"):
        models.model_choices(_rules(local=local), DEFAULTS)


def test_a_base_url_refused_for_the_mistral_choice_is_named_without_its_userinfo(tmp_path: Path) -> None:
    """M-18: the refusal is shown on the page; a `user:password@` in `LLM_BASE_URL` is not."""
    environ = MISTRAL_ENV | {"LLM_BASE_URL": "http://fake-user:fake-pw@127.0.0.1:4000/v1"}
    with pytest.raises(ConfigError) as excinfo:
        models.mistral_settings(environ, tmp_path / ".env")
    assert "'http://127.0.0.1:4000/v1'" in str(excinfo.value)
    assert "fake-user" not in str(excinfo.value)
    assert "fake-pw" not in str(excinfo.value)

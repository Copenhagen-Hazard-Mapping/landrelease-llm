# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The models the Ask page offers, `answer/models.py` (Gate 1 package F; VL.2, VL.3, VL.12): the committed choices
and the load checks. Local models only (CHM item 11a, 2026-11-16); the refusals of other clients and of a base URL
that is not loopback are in `test_local_only.py`.

No network, no model.
"""

from typing import Any

import pytest

from landrelease_llm.answer import models
from landrelease_llm.answer.prompt import load_answer_rules
from landrelease_llm.database import ConfigError
from landrelease_llm.retrieval.defaults import load_defaults

DEFAULTS = {"sensitivity": ["public", "internal"]}


def _rules(**entries: dict[str, Any]) -> dict[str, Any]:
    local = load_answer_rules()["models"]["gemma-local"] | {"label": "Local"}
    return {"default_model": "local", "models": {"local": local} | entries}


def test_the_committed_rules_offer_only_the_local_model() -> None:
    """Owner, 2026-11-13 (M-11); CHM item 11a, 2026-11-16."""
    choices = models.model_choices(load_answer_rules(), load_defaults())
    assert load_answer_rules()["default_model"] == "gemma-local"
    assert [(c.key, c.label, c.client) for c in choices.values()] == [
        ("gemma-local", "Gemma 4 26B A4B (local)", models.OLLAMA)
    ]
    assert choices["gemma-local"].sensitivity == ("public", "internal")


def test_a_second_local_entry_is_offered_with_its_own_documents() -> None:
    second = _rules()["models"]["local"] | {"label": "Second", "sensitivity": ["public"]}
    choices = models.model_choices(_rules(second=second), DEFAULTS)
    assert [(c.key, c.sensitivity) for c in choices.values()] == [
        ("local", ("public", "internal")),
        ("second", ("public",)),
    ]


def test_a_sensitivity_outside_retrieval_is_refused() -> None:
    rules = _rules(local=_rules()["models"]["local"] | {"sensitivity": ["public", "restricted"]})
    with pytest.raises(ConfigError, match="restricted"):
        models.model_choices(rules, DEFAULTS)


def test_an_unknown_client_and_a_default_that_is_not_offered_are_refused() -> None:
    with pytest.raises(ConfigError, match="client 'vllm'"):
        models.model_choices(_rules(local={"label": "L", "client": "vllm", "sensitivity": ["public"]}), DEFAULTS)
    with pytest.raises(ConfigError, match="default_model 'gone'"):
        models.model_choices(_rules() | {"default_model": "gone"}, DEFAULTS)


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


def test_a_refused_base_url_is_named_by_its_host_only() -> None:
    """M-18: the refusal is shown on the page; a `user:password@` in the base URL is not."""
    local = _rules()["models"]["local"] | {"base_url": "http://fake-user:fake-pw@llm.example:11434"}
    with pytest.raises(ConfigError) as excinfo:
        models.model_choices(_rules(local=local), DEFAULTS)
    assert "host 'llm.example' is not loopback" in str(excinfo.value)
    assert "fake-user" not in str(excinfo.value) and "fake-pw" not in str(excinfo.value)

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A made-up Ollama for the extraction's run and pilot tests (P5b, group 3), behind `httpx.MockTransport`, and the
made-up records it answers. Nothing leaves the test.

The model answers each description with its scripted reply; a warm-up (no messages) starts a new load, after which
the first call reports 500 prompt tokens and every later one 60, as if the prefix were reused. With thinking on, the
message carries made-up thinking text.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx
from extraction_fixture import answer, extraction_rules, model_reply, record

from landrelease_llm.extraction.client import OllamaChatModel, OllamaSettings

MODEL = "gemma4-26b:q4km"
DIGEST = "001e5dafc3c7" + "b" * 52
FIRST_PROMPT, LATER_PROMPT = 500, 60
POINT = (2.718281, 2.414213)  # in D-1; never to appear in an output

TEXTS = {
    "R-1": "A roadside bomb killed two soldiers in Old Town, Northland.",
    "R-2": "An air strike hit Harbour, killing dozens of people.",
    "R-3": "A made-up text the model answers badly.",
    "R-4": "An old mine exploded in Southland, injuring a shepherd.",
}
REFERENCES = {
    "R-1": {"explosiveWeapon1": "IED", "perpetratorGroup": "Northern army", "intendedTarget": "Soldiers"},
    "R-2": {"explosiveWeapon1": "Air strike", "perpetratorGroup": "Group X", "intendedTarget": "Not reported"},
    "R-3": {"explosiveWeapon1": "IED", "perpetratorGroup": "Group X", "intendedTarget": "Soldiers"},
    "R-4": {
        "explosiveWeapon1": "Mine",
        "perpetratorGroup": "Group X",
        "intendedTarget": "Soldiers",
        "launchMethod": "Mine",
        "unexploded": "an old mine",
        "admin1": "South",
    },
}
REPLIES: dict[str, Any] = {
    TEXTS["R-1"]: model_reply(
        weapon_type=answer("E-5", "roadside bomb"),
        target=answer("A-2", "soldiers"),
        legacy_ordnance=answer("no", "A roadside bomb"),
        armed_killed=answer(2, "killed two soldiers"),
        place_as_written=answer("Old Town", "Old Town"),
        province_as_written=answer("Northland", "Northland"),
    ),
    TEXTS["R-2"]: model_reply(
        weapon_type=answer("E-4", "air strike"),
        activation=answer("E-6", "air strike"),
        legacy_ordnance=answer("no", "An air strike", "medium"),
        killed_total=answer(30, "killing dozens of people"),
        place_as_written=answer("Harbour", "Harbour"),
    ),
    TEXTS["R-3"]: "This is not JSON.",
    TEXTS["R-4"]: model_reply(
        weapon_type=answer("E-8", "old mine"),
        legacy_ordnance=answer("yes", "An old mine"),
        civilians_injured=answer(1, "injuring a shepherd"),
        province_as_written=answer("Southland", "Southland"),
    ),
}


def corpus() -> list[dict[str, Any]]:
    defaults = {"activationMethod": "Unclear", "unexploded": None, "admin1": "North"}
    return [record(key, TEXTS[key], POINT, **{**defaults, **REFERENCES[key]}) for key in TEXTS]


def run_rules(**changes: Any) -> dict[str, Any]:
    """The repository's rules with a sample of the mine stratum alone, so the pilot draws from the other three."""
    rules = extraction_rules(**changes)
    rules["sample"] = {**rules["sample"], "size": 1, "random_min": 0, "expected_mine_stratum": 1}
    rules["pilot"] = {**rules["pilot"], "size": 3}
    return rules


class FakeOllama:
    """Answers `/api/tags`, `/api/show`, `/api/version` and `/api/chat`; keeps every chat body."""

    def __init__(self, digest: str = DIGEST, unavailable: tuple[str, ...] = ()) -> None:
        self.digest = digest
        self.unavailable = unavailable
        self.bodies: list[dict[str, Any]] = []
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": MODEL, "digest": self.digest}]})
        if path == "/api/show":
            return httpx.Response(200, json={"details": {"quantization_level": "Q4_K_M"}, "model_info": {}})
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.0-test"})
        return self._chat(json.loads(request.content))

    def _chat(self, body: dict[str, Any]) -> httpx.Response:
        self.bodies.append(body)
        if not body["messages"]:
            self.calls = 0
            return httpx.Response(200, json={"message": {"role": "assistant", "content": ""}, "done": True})
        description = body["messages"][-1]["content"]
        if description in self.unavailable:
            return httpx.Response(503)
        self.calls += 1
        reply = REPLIES[description]
        message = {"role": "assistant", "content": reply if isinstance(reply, str) else json.dumps(reply)}
        if body["think"]:
            message["thinking"] = "Made-up thinking."
        return httpx.Response(
            200,
            json={
                "message": message,
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": FIRST_PROMPT if self.calls == 1 else LATER_PROMPT,
                "prompt_eval_duration": 900_000_000 if self.calls == 1 else 40_000_000,
                "eval_count": 40,
                "eval_duration": 450_000_000,
                "total_duration": 1_500_000_000,
            },
        )

    def chat_bodies(self) -> list[dict[str, Any]]:
        return [body for body in self.bodies if body["messages"]]

    def factory(self) -> Callable[[OllamaSettings], OllamaChatModel]:
        return lambda settings: OllamaChatModel(settings, transport=httpx.MockTransport(self))

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The smoke command (owner, 2026-10-09) — run by the owner with the key, before the dated model ID is fixed.

    (cd landrelease-llm && LLM_MODEL=<model ID> .venv/bin/python -m landrelease_llm.answer.smoke)

One fixed prompt without any document text, streamed; prints the model the API reports, the number of characters
received, the finish reason and the token usage, each "missing" when the API sent none. Run it once per model to
compare two. A request the provider refuses (4xx) prints the provider's own message too. For a model in
`llm.REASONING_EFFORT` it prints the effort sent and, unless that is "none", the characters of reasoning dropped —
a count, never the reasoning (Phase 9, owner, 2026-11-12). `MISTRAL_API_KEY` from the
shell, as for every call; nothing is recorded and no database is opened.
"""

import argparse
import logging
import os
import sys
from collections.abc import Callable, Sequence

from landrelease_llm.answer.llm import (
    NO_REASONING,
    REASONING_EFFORT,
    ChatError,
    ChatModel,
    ChatSettings,
    Message,
    OpenAICompatibleChatModel,
    Reply,
)
from landrelease_llm.database import ConfigError
from landrelease_llm.safe_text import terminal_safe

SMOKE_MESSAGES = (
    Message("system", "You are a connection test. Answer in one short sentence."),
    Message("user", "Name three colours of a rainbow."),
)
MISSING = "missing"


def _or_missing(value: object) -> str:
    return MISSING if value is None else str(value)


def report(reply: Reply, effort: str | None = None) -> list[str]:
    """What the API returned, one line each; with `effort`, the reasoning effort sent and the reasoning dropped."""
    lines = [
        f"model: {terminal_safe(reply.model or MISSING)}",
        f"characters received: {len(reply.text)}",
        f"finish reason: {_or_missing(reply.finish_reason)}",
        f"tokens: prompt {_or_missing(reply.prompt_tokens)}, completion {_or_missing(reply.completion_tokens)}",
    ]
    if effort is not None:
        lines.append(f"reasoning_effort sent: {effort}")
    if effort not in (None, NO_REASONING):
        lines.append(f"reasoning dropped: {reply.reasoning_chars} characters")
    return lines


def run(model: ChatModel, write: Callable[[str], None], effort: str | None = None) -> Reply:
    """Stream the fixed prompt to the end and write the report."""
    stream = model.stream(SMOKE_MESSAGES)
    for _ in stream:
        pass
    for line in report(stream.reply, effort):
        write(line)
    return stream.reply


def _write(line: str) -> None:
    sys.stdout.write(line + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stream one fixed prompt and report what the API returned (owner only)."
    )
    parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    try:
        settings = ChatSettings.from_environment(os.environ)
    except ConfigError as error:
        sys.stderr.write(f"{error}\n")
        return 2
    model = OpenAICompatibleChatModel(settings)
    try:
        run(model, _write, REASONING_EFFORT.get(settings.model))
    except ChatError as error:
        sys.stderr.write(f"failed: {error}\n")
        if error.provider_message:
            sys.stderr.write(f"provider's message: {terminal_safe(error.provider_message)}\n")
        return 1
    finally:
        model.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

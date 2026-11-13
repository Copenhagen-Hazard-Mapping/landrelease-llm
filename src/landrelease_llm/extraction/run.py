# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A run (P5b, owner, 2026-10-13): the selected records, one request each, checked and written as they come.

- **Selection:** the sample (the mine stratum and the seeded random stratum), every record (`--all`), or the pilot's.
- **Before anything is written** the model is identified: a digest that does not start with the rules' prefix writes
  nothing (`ModelNotPinned`). Then the run directory `<EXTRACT_OUTPUT_DIR>/<run ID>`, the run ID being the start time
  in UTC and the code revision; the manifest, with the source's fixed key (`source_key`, the rules' `corpus.source_key`,
  P5b C) beside the attribution line; the warm-up with the run's options; the records.
- **Per record:** the reply, then the checks. A refused reply (thinking text with the switch off, cut, not JSON, not
  matching the schema) or a reply timeout makes the record `failed`, with its raw reply kept, and the run goes on.
  Ollama unavailable after the client's one retry stops the run: the record in progress is not written, and
  `--resume` continues.
- **Each reply line** holds the call's number in this process (1 after each warm-up), so the pilot can compare the
  first call's `prompt_eval_count` with the later ones. The prompt-size rule after a cached prefix is not built: it is
  built only if the pilot shows the counts drop.
- **At the end:** `extraction.csv` and `areas.json` from the evidence lines, and the manifest with its end time and
  counts by status.
- **Resume** skips the records already in `replies.jsonl` and refuses unless the code revision, the rules' SHA-256,
  the prompt version, the model's digest and every input's SHA-256, each workbook's included, equal the manifest's.

Logs name event IDs and counts only, never a description.
"""

import json
import logging
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from landrelease_llm.answer.llm import ChatTimeout, ChatUnavailable
from landrelease_llm.extraction import prompt
from landrelease_llm.extraction.checks import check_reply
from landrelease_llm.extraction.client import ModelIdentity, OllamaChatModel, OllamaSettings, RawReply, ReplyRefused
from landrelease_llm.extraction.corpus import Record, draw_sample
from landrelease_llm.extraction.outputs import (
    AREAS,
    EVIDENCE,
    EXTRACTED,
    EXTRACTION,
    FAILED,
    MANIFEST,
    REPLIES,
    append_line,
    areas,
    evidence_line,
    failed_line,
    final_lines,
    read_lines,
    stamped,
    write_extraction_csv,
    write_json,
)
from landrelease_llm.extraction.problems import Problem, refuse_if_any
from landrelease_llm.extraction.schema import schema_sha256
from landrelease_llm.extraction.setup import Setup, rules_sha256
from landrelease_llm.safe_text import terminal_safe

logger = logging.getLogger("landrelease_llm.extraction.run")

ALL, SAMPLE, PILOT = "all", "sample", "pilot"
RUNNING, COMPLETE = "running", "complete"
REVISION = re.compile(r"[A-Za-z0-9._-]+")
ModelFactory = Callable[[OllamaSettings], OllamaChatModel]


@dataclass(frozen=True)
class Selection:
    """The records of a run, in the order they are sent; `detail` what the manifest records beside the mode."""

    mode: str
    ids: tuple[str, ...]
    detail: Mapping[str, Any]


def all_selection(setup: Setup) -> Selection:
    return Selection(ALL, tuple(r.event_id for r in setup.records), {"ids": ALL})


def sample_selection(setup: Setup) -> Selection:
    sample = draw_sample(setup.records, setup.rules)
    strata = {"mine": list(sample.mine), "random": list(sample.random)}
    return Selection(SAMPLE, sample.ids, {"seed": sample.seed, "strata": strata})


def selection_entry(selection: Selection) -> dict[str, Any]:
    """The manifest's record of the selection: the IDs per stratum, `all`, or the pilot's IDs."""
    listed = {"ids": list(selection.ids)} if selection.mode == PILOT else {}
    return {"mode": selection.mode, **selection.detail, **listed}


def selection_of(entry: Mapping[str, Any], records: Sequence[Record]) -> tuple[str, ...]:
    """The IDs a manifest's selection names, in their order."""
    if entry["mode"] == ALL:
        return tuple(r.event_id for r in records)
    if entry["mode"] == SAMPLE:
        return (*entry["strata"]["mine"], *entry["strata"]["random"])
    return tuple(entry["ids"])


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id(revision: str) -> str:
    """The start time in UTC and the code revision; a revision that cannot name a directory is refused."""
    if not REVISION.fullmatch(revision):
        raise ValueError(f"code revision {revision!r}: use letters, digits, '.', '_' and '-' only")
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{revision}"


def _identity(identity: ModelIdentity) -> dict[str, Any]:
    return {
        "name": identity.name,
        "digest": identity.digest,
        "quantisation": identity.quantisation,
        "context_length": identity.context_length,
        "ollama_version": identity.ollama_version,
    }


def new_manifest(
    setup: Setup,
    selection: Selection,
    revision: str,
    identifier: str,
    identity: ModelIdentity,
    settings: OllamaSettings,
    pilot: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Every item a manifest holds; the end time and the counts follow at the end of the run."""
    rules = setup.rules
    manifest = {
        "run_id": identifier,
        "code_revision": revision,
        "status": RUNNING,
        "started": now(),
        "ended": None,
        "model": _identity(identity),
        "think": settings.think,
        "options": {**settings.options, "num_predict": settings.num_predict},
        "keep_alive": settings.keep_alive,
        "thinking_choice": {"think": settings.think, "pilot": pilot},
        "prompt_version": prompt.PROMPT_VERSION,
        "schema_sha256": schema_sha256(setup.reply_model),
        "inputs": {**setup.hashes, "rules": rules_sha256(rules)},
        "selection": selection_entry(selection),
        "source_key": rules["corpus"]["source_key"],
        "seeds": {
            "options": rules["options"]["seed"],
            "sample": rules["sample"]["seed"],
            "pilot": rules["pilot"]["seed"],
        },
        "counts": {EXTRACTED: 0, FAILED: 0},
    }
    return stamped(manifest, setup.source, setup.workbooks)


def reply_line(
    record: Record, identifier: str, call: int, raw: RawReply | None, seconds: float, error: str | None, think: bool
) -> dict[str, Any]:
    """The raw reply and its counts; the thinking text only with thinking on."""
    line: dict[str, Any] = {"event_id": record.event_id, "run_id": identifier, "call": call}
    line["content"] = raw.content if raw else None
    if think:
        line["thinking"] = raw.thinking if raw else None
    line |= {
        "done_reason": raw.done_reason if raw else None,
        "prompt_eval_count": raw.prompt_eval_count if raw else None,
        "eval_count": raw.eval_count if raw else None,
        "durations_ns": dict(raw.durations_ns) if raw else {},
        "seconds": round(seconds, 3),
        "error": error,
    }
    return line


def extract_one(
    setup: Setup, model: OllamaChatModel, record: Record, identifier: str, call: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The evidence line and the reply line of one record; Ollama unavailable is raised, not written."""
    think, started = model.settings.think, time.monotonic()
    try:
        reply = model.chat(prompt.prompt_messages(setup.fixed, record.description), setup.reply_model)
    except ChatUnavailable:
        raise  # before ChatTimeout: a connect timeout is both, and stops the run
    except ReplyRefused as refused:
        seconds, error = time.monotonic() - started, type(refused).__name__
        return failed_line(record.event_id, identifier, error), reply_line(
            record, identifier, call, refused.raw, seconds, error, think
        )
    except ChatTimeout as timeout:
        seconds, error = time.monotonic() - started, type(timeout).__name__
        return failed_line(record.event_id, identifier, error), reply_line(
            record, identifier, call, None, seconds, error, think
        )
    seconds = time.monotonic() - started
    extraction = check_reply(reply.value, record.description, setup.context)
    evidence = evidence_line(record.event_id, identifier, extraction)
    return evidence, reply_line(record, identifier, call, reply.raw, seconds, None, think)


def extract_records(setup: Setup, model: OllamaChatModel, run_dir: Path, records: Sequence[Record]) -> None:
    """Each record in turn, its evidence line written before its reply line, both as they come."""
    identifier = json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))["run_id"]
    for call, record in enumerate(records, start=1):
        evidence, reply = extract_one(setup, model, record, identifier, call)
        append_line(run_dir / EVIDENCE, stamped(evidence, setup.source, setup.workbooks))
        append_line(run_dir / REPLIES, stamped(reply, setup.source, setup.workbooks))
        shown = terminal_safe(record.event_id)  # the corpus's text (M-29)
        logger.info("record %d of %d: %s %s", call, len(records), shown, evidence["status"])


def finish(setup: Setup, run_dir: Path) -> None:
    """`extraction.csv`, `areas.json` and the manifest's end time and counts."""
    manifest = json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))
    lines = final_lines(run_dir)
    write_extraction_csv(run_dir / EXTRACTION, lines, setup.workbooks, setup.source)
    used = {"run_id": manifest["run_id"], "areas": areas(lines)}
    write_json(run_dir / AREAS, stamped(used, setup.source, setup.workbooks))
    counts = Counter(line["status"] for line in lines)
    manifest |= {"status": COMPLETE, "ended": now(), "counts": {EXTRACTED: counts[EXTRACTED], FAILED: counts[FAILED]}}
    write_json(run_dir / MANIFEST, manifest)
    logger.info("run %s: %d extracted, %d failed", manifest["run_id"], counts[EXTRACTED], counts[FAILED])


def _records(setup: Setup, ids: Sequence[str]) -> list[Record]:
    index = {record.event_id: record for record in setup.records}
    return [index[event_id] for event_id in ids]


def execute(
    setup: Setup,
    selection: Selection,
    revision: str,
    run_dir: Path,
    identifier: str,
    chat_model: ModelFactory,
    pilot: Mapping[str, Any] | None = None,
) -> Path:
    """One run into `run_dir`, which is made only once the model is identified."""
    settings = OllamaSettings.from_rules(setup.rules)
    model = chat_model(settings)
    try:
        identity = model.identify()
        run_dir.mkdir(parents=True)
        write_json(run_dir / MANIFEST, new_manifest(setup, selection, revision, identifier, identity, settings, pilot))
        model.warm_up()
        extract_records(setup, model, run_dir, _records(setup, selection.ids))
        finish(setup, run_dir)
    finally:
        model.close()
    return run_dir


def start_run(
    setup: Setup,
    selection: Selection,
    revision: str,
    chat_model: ModelFactory = OllamaChatModel,
    pilot: Mapping[str, Any] | None = None,
) -> Path:
    """A new run in `EXTRACT_OUTPUT_DIR`; `pilot` the pilot's report, recorded with the thinking choice."""
    identifier = run_id(revision)
    return execute(setup, selection, revision, setup.inputs.output_dir / identifier, identifier, chat_model, pilot)


def _short(value: object) -> str:
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k}={str(v)[:12]}" for k, v in sorted(value.items())) + "}"
    return str(value)[:12] if isinstance(value, str) and len(value) == 64 else repr(value)


def resume_problems(manifest: Mapping[str, Any], setup: Setup, revision: str, identity: ModelIdentity) -> list[Problem]:
    """Every difference from the manifest that would mix two runs' results."""
    now_values = {
        "code_revision": revision,
        "prompt_version": prompt.PROMPT_VERSION,
        "model.digest": identity.digest,
        **{f"inputs.{key}": value for key, value in {**setup.hashes, "rules": rules_sha256(setup.rules)}.items()},
    }
    before = {
        "code_revision": manifest["code_revision"],
        "prompt_version": manifest["prompt_version"],
        "model.digest": manifest["model"]["digest"],
        **{f"inputs.{key}": value for key, value in manifest["inputs"].items()},
    }
    keys = sorted(now_values.keys() | before.keys())
    return [
        Problem("resume_differs", key, f"the run has {_short(before.get(key))}, now {_short(now_values.get(key))}")
        for key in keys
        if before.get(key) != now_values.get(key)
    ]


def resume_run(setup: Setup, run_dir: Path, revision: str, chat_model: ModelFactory = OllamaChatModel) -> Path:
    """The records of `run_dir`'s selection not yet in its `replies.jsonl`; refused on any difference."""
    manifest = json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))
    model = chat_model(OllamaSettings.from_rules(setup.rules))
    try:
        refuse_if_any(resume_problems(manifest, setup, revision, model.identify()))
        done = {line["event_id"] for line in read_lines(run_dir / REPLIES)}
        selected = _records(setup, selection_of(manifest["selection"], setup.records))
        todo = [record for record in selected if record.event_id not in done]
        logger.info("resume %s: %d replied, %d to go", manifest["run_id"], len(done), len(todo))
        model.warm_up()
        extract_records(setup, model, run_dir, todo)
        finish(setup, run_dir)
    finally:
        model.close()
    return run_dir

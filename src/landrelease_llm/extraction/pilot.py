# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The pilot (P5b, owner, 2026-10-13): the same records from outside the sample, thinking off twice and on once.

- **The records:** `pilot.size` of those outside the sample, drawn with the pilot's own seed (rules file).
- **The passes** (rules file, `pilot.passes`): each a run of its own in `<EXTRACT_OUTPUT_DIR>/pilot-<run ID>/<pass>`,
  with the thinking switch the pass names and every other setting the rules file's. A re-pilot may name some of them
  (`--passes off-1 off-2`, owner, 2026-10-14); a name the rules file does not hold is refused before any request.
- **`pilot.json`** beside them: per pass, the time per record (median, maximum), the failed count, and
  `prompt_eval_count` and `prompt_eval_duration` for the first call against the later ones, which shows whether
  Ollama reuses the prefix; the byte-identical replies of the first two passes with thinking off; the air-strike
  report: for each record whose `explosiveWeapon1` CHM maps at or below the concepts file's `reports.uxo_block`
  node, the model's weapon type per pass, as stable ID and label, air strikes (`reports.air_strike`) marked, with
  counts. No description.
- **Accuracy per field** against the reference is the `evaluate` command's, over the pass directories.

The reference field is read only after every pass's replies are in. The thinking choice is the owner's; this module
reports the numbers and chooses nothing.
"""

import logging
import random
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from landrelease_llm.extraction.concepts import Node, at_or_below, by_stable_id
from landrelease_llm.extraction.corpus import draw_sample
from landrelease_llm.extraction.crosswalk import collapse
from landrelease_llm.extraction.outputs import FAILED, REPLIES, final_lines, read_lines, stamped, write_json
from landrelease_llm.extraction.problems import Problem, refuse_if_any
from landrelease_llm.extraction.run import PILOT, ModelFactory, Selection, execute, run_id
from landrelease_llm.extraction.setup import Setup

logger = logging.getLogger("landrelease_llm.extraction.pilot")

REPORT = "pilot.json"
REPORT_NODES = ("uxo_block", "air_strike")
NS_PER_MS = 1_000_000


def pilot_selection(setup: Setup) -> Selection:
    """`pilot.size` records from outside the sample, by the pilot's seed, sorted."""
    pilot, sample = setup.rules["pilot"], set(draw_sample(setup.records, setup.rules).ids)
    others = sorted(r.event_id for r in setup.records if r.event_id not in sample)
    drawn = random.Random(pilot["seed"]).sample(others, min(pilot["size"], len(others)))
    return Selection(PILOT, tuple(sorted(drawn)), {"seed": pilot["seed"]})


def report_nodes(setup: Setup) -> tuple[Node, Node]:
    """The uxo block's node and the air strikes' node from the concepts file; refused when either is not named."""
    reports = setup.concepts.get("reports") or {}
    unset = [key for key in REPORT_NODES if not (reports.get(key) or {}).get("stable_id")]
    detail = "name it in the concepts file by stable ID and label, for the air-strike report"
    refuse_if_any(Problem("report_node_unset", f"reports.{key}", detail) for key in unset)
    index = by_stable_id(setup.nodes)
    return index[reports["uxo_block"]["stable_id"]], index[reports["air_strike"]["stable_id"]]


def _spread(values: Sequence[float]) -> dict[str, float] | None:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)} if values else None


def pass_entry(name: str, think: bool, run_dir: Path) -> dict[str, Any]:
    """One pass's time, failures and prompt counts, the first call apart from the later ones."""
    replies = read_lines(run_dir / REPLIES)
    seconds = [line["seconds"] for line in replies]
    counts = [line["prompt_eval_count"] for line in replies if line["prompt_eval_count"] is not None]
    first = [line for line in replies if line["call"] == 1]
    later = [line for line in replies if line["call"] > 1]
    durations = [line["durations_ns"].get("prompt_eval_duration") for line in later]
    first_ns = first[0]["durations_ns"].get("prompt_eval_duration") if first else None
    later_ms = [ns / NS_PER_MS for ns in durations if ns is not None]
    return {
        "name": name,
        "think": think,
        "run_dir": run_dir.name,
        "records": len(replies),
        "failed": sum(1 for line in replies if line["error"]),
        "seconds_per_record": {"median": statistics.median(seconds), "max": max(seconds)} if seconds else None,
        "prompt_eval_count": {
            "first": first[0]["prompt_eval_count"] if first else None,
            "later": _spread([line["prompt_eval_count"] for line in later if line["prompt_eval_count"] is not None]),
            "calls": counts,
        },
        "prompt_eval_ms": {
            "first": first_ns / NS_PER_MS if first_ns is not None else None,
            "later_median": statistics.median(later_ms) if later_ms else None,
        },
    }


def determinism(passes: Sequence[tuple[str, bool, Path]]) -> dict[str, Any] | None:
    """The records whose raw reply is byte-identical in the first two passes with thinking off."""
    off = [(name, run_dir) for name, think, run_dir in passes if not think][:2]
    if len(off) < 2:
        return None
    first, second = ({line["event_id"]: line["content"] for line in read_lines(d / REPLIES)} for _, d in off)
    common = sorted(first.keys() & second.keys())
    same = sum(1 for event_id in common if first[event_id] == second[event_id])
    return {"compared": [name for name, _ in off], "records": len(common), "byte_identical": same}


def _concept(line: Mapping[str, Any] | None) -> dict[str, str | None]:
    if line is None or line["status"] == FAILED:
        return {"stable_id": FAILED, "label": None}
    weapon = line["fields"]["weapon_type"]
    return {"stable_id": weapon["stable_id"] or weapon["value"], "label": weapon["label"]}


def _named(node: Node) -> dict[str, str | None]:
    return {"stable_id": node.stable_id, "label": node.label}


def _shown(concept: Mapping[str, str | None]) -> str:
    return " ".join(part for part in (concept["stable_id"], concept["label"]) if part)


def _uxo_records(setup: Setup, ids: Sequence[str], uxo: Node, air: Node) -> list[dict[str, Any]]:
    """The records CHM maps at or below the uxo block, with their reference value and concepts."""
    field, index = setup.rules["reference"]["weapon_type"], {r.event_id: r for r in setup.records}
    found = []
    for event_id in ids:
        value = index[event_id].reference.get(field)
        entry = setup.crosswalk.lookup(field, value)
        targets = [setup.nodes[target] for target in entry.targets] if entry else []
        if any(at_or_below(node, uxo) for node in targets):
            reference = [_named(node) for node in targets]
            strike = any(at_or_below(node, air) for node in targets)
            entry = {"event_id": event_id, "reference_value": collapse(value), "reference": reference}
            found.append({**entry, "air_strike": strike})
    return found


def air_strikes(
    setup: Setup, selection: Selection, passes: Sequence[tuple[str, bool, Path]], uxo: Node, air: Node
) -> dict[str, Any]:
    """The model's weapon type per pass for the records under the uxo block, air strikes marked, with counts."""
    records = _uxo_records(setup, selection.ids, uxo, air)
    counts: dict[str, Any] = {}
    for name, _, run_dir in passes:
        lines = {line["event_id"]: line for line in final_lines(run_dir)}
        for entry in records:
            entry.setdefault("model", {})[name] = _concept(lines.get(entry["event_id"]))
        shown = [(entry["air_strike"], _shown(entry["model"][name])) for entry in records]
        counts[name] = {
            "uxo_block": dict(Counter(concept for _, concept in shown)),
            "air_strike": dict(Counter(concept for strike, concept in shown if strike)),
        }
    return {"uxo_block": _named(uxo), "air_strike": _named(air), "records": records, "counts": counts}


def chosen_passes(setup: Setup, names: Sequence[str] | None) -> list[Mapping[str, Any]]:
    """The rules file's passes named by `names`, in the rules file's order; all of them for None."""
    passes = setup.rules["pilot"]["passes"]
    unknown = [name for name in names or () if name not in {entry["name"] for entry in passes}]
    if unknown:
        known = ", ".join(entry["name"] for entry in passes)
        raise ValueError(f"pilot passes {', '.join(map(repr, unknown))}: the rules file names {known}")
    return [entry for entry in passes if names is None or entry["name"] in names]


def run_pilot(setup: Setup, revision: str, chat_model: ModelFactory, passes: Sequence[str] | None = None) -> Path:
    """The pilot's passes, all or those named, then `pilot.json`; refused before any request without the report's
    nodes or with a pass the rules file does not name."""
    uxo, air = report_nodes(setup)
    chosen = chosen_passes(setup, passes)
    selection, identifier = pilot_selection(setup), f"pilot-{run_id(revision)}"
    pilot_dir, done = setup.inputs.output_dir / identifier, []
    for entry in chosen:
        pass_setup = replace(setup, rules={**setup.rules, "think": entry["think"]})
        run_dir = pilot_dir / entry["name"]
        execute(pass_setup, selection, revision, run_dir, f"{identifier}-{entry['name']}", chat_model)
        done.append((entry["name"], entry["think"], run_dir))
    report = {
        "pilot_id": identifier,
        "code_revision": revision,
        "seed": selection.detail["seed"],
        "records": list(selection.ids),
        "passes": [pass_entry(*entry) for entry in done],
        "determinism": determinism(done),
        "air_strikes": air_strikes(setup, selection, done, uxo, air),
        "accuracy": "per field from the evaluate command, over the pass directories",
    }
    write_json(pilot_dir / REPORT, stamped(report, setup.source, setup.workbooks))
    log_report(report)
    return pilot_dir


def log_report(report: Mapping[str, Any]) -> None:
    """The pilot's numbers, counts and IDs only."""
    logger.info("pilot %s: %d records", report["pilot_id"], len(report["records"]))
    for entry in report["passes"]:
        counts, seconds = entry["prompt_eval_count"], entry["seconds_per_record"] or {}
        logger.info(
            "  %s (think %s): %d failed; seconds per record median %s, max %s; prompt tokens first %s, later %s",
            entry["name"],
            entry["think"],
            entry["failed"],
            seconds.get("median"),
            seconds.get("max"),
            counts["first"],
            counts["later"],
        )
    logger.info("  byte-identical with thinking off: %s", report["determinism"])
    for name, counts in report["air_strikes"]["counts"].items():
        logger.info("  %s, under the uxo block: %s; air strikes: %s", name, counts["uxo_block"], counts["air_strike"])

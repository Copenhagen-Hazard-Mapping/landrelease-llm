# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The extraction's commands (P5b) — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.extraction check [--ontology-dir DIR] [--compare DIR])
    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.extraction pilot --code-revision REV [--passes NAME...])
    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.extraction run --code-revision REV [--all]
        [--pilot PILOT_JSON])
    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.extraction run --code-revision REV --resume RUN_DIR)
    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.extraction evaluate --code-revision REV RUN_DIR...)
    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.extraction figures RUN_DIR)
    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.extraction load RUN_DIR [--current] [--replace])
    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.extraction ingest --code-revision REV [--all]
        [--pilot PILOT_JSON])

`check` is read-only: it reads the tree in `--ontology-dir` (default `EXTRACT_ONTOLOGY_DIR`), the owner's concepts
file (`EXTRACT_CONCEPTS_FILE`) and crosswalk (`EXTRACT_CROSSWALK_FILE`), and, when set, the boundary files
(`GAZETTEER_ADM1_FILE`, `GAZETTEER_ADM2_FILE`), the owner's district table (`GAZETTEER_DISTRICTS_FILE`) and the
corpus (`EXTRACT_CORPUS_FILE`). Exit 0: nothing stops a run; 1: something does, listed at the end; 2: an input
could not be read.

`pilot` and `run` read every one of those keys and write into `EXTRACT_OUTPUT_DIR`; they call Ollama on loopback.
`pilot` runs the pilot's records with thinking off twice and on once, or the passes `--passes` names, and writes
`pilot.json`; `run` the sample, or
every record with `--all`, or continues a stopped run with `--resume`; `--pilot` records the pilot's report with the
thinking choice in the manifest. Exit 0: done; 1: refused before any request, every problem listed; 2: an input
could not be read; 3: the model refused or stopped the run (`run --resume` continues a stopped one).

`evaluate` reads the same keys, never calls the model, and writes `metrics.json` into each run directory, and
`disagreements.csv` into a sample run's, then each run's figures. Runs given together are compared with each other.
Exit 0: written; 1: a run is not complete or its workbooks are not the tree in use; 2: an input could not be read;
4: `metrics.json` written, the figures not (`figures RUN_DIR` draws them again).

`figures` reads no `.env` key: only the run directory's `metrics.json`, `manifest.json` and `extraction.csv`, and the
rules file. It writes the PNG files into `RUN_DIR/figures/`. Exit 0: written; 1: no `metrics.json` (evaluate first);
2: an input could not be read.

`load` stores one complete run in schema `extraction` of the development database (`DEV_DATABASE_URL`, local guard),
in one transaction (`load.py`); `--current` makes it its source's current run (selection `all` only), `--replace`
replaces a run loaded before. Exit 0: loaded; 1: refused, nothing written; 2: an input could not be read, or
`DEV_DATABASE_URL` is unset or not local; 4: a database error, rolled back.

`ingest` runs `check`, `run` (with its arguments), `evaluate` and `load` (with `--current` for `--all`) through the
same functions, stops at the first failure with that step's exit code, and logs the commands to continue. It has no
resume of its own.
"""

import argparse
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from landrelease_llm.answer.llm import ChatError
from landrelease_llm.database import ConfigError, read_env_file, require_dev_url
from landrelease_llm.extraction import paths
from landrelease_llm.extraction.check import CheckInputs, run_check
from landrelease_llm.extraction.client import OllamaChatModel, load_extraction_rules
from landrelease_llm.extraction.evaluate import evaluate
from landrelease_llm.extraction.figures import NotEvaluated, write_figures
from landrelease_llm.extraction.load import Option, load_command
from landrelease_llm.extraction.pilot import run_pilot
from landrelease_llm.extraction.problems import RunRefused
from landrelease_llm.extraction.run import all_selection, resume_run, sample_selection, start_run
from landrelease_llm.extraction.setup import RunInputs, Setup, prepare
from landrelease_llm.ontology.rules import load_rules

logger = logging.getLogger("landrelease_llm.extraction")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m landrelease_llm.extraction")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="read-only: the tree, the concepts file, the crosswalk, the inputs")
    check.add_argument("--ontology-dir", type=Path, help="the tree to check (default: EXTRACT_ONTOLOGY_DIR)")
    check.add_argument("--compare", type=Path, help="a second tree, compared with the first by stable ID")
    pilot = commands.add_parser("pilot", help="the pilot's records, thinking off twice and on once")
    pilot.add_argument("--code-revision", required=True, help="the code revision the outputs are recorded with")
    pilot.add_argument("--passes", nargs="+", metavar="NAME", help="only these of the rules file's passes")
    run = commands.add_parser("run", help="the sample, every record (--all), or a stopped run (--resume)")
    run.add_argument("--code-revision", required=True, help="the code revision the outputs are recorded with")
    which = run.add_mutually_exclusive_group()
    which.add_argument("--all", action="store_true", help="every record of the corpus instead of the sample")
    which.add_argument("--resume", type=Path, metavar="RUN_DIR", help="continue this run's directory")
    run.add_argument("--pilot", type=Path, metavar="PILOT_JSON", help="the pilot's report, kept in the manifest")
    scoring = commands.add_parser("evaluate", help="complete runs against the reference: metrics.json in each")
    scoring.add_argument("--code-revision", required=True, help="the code revision the metrics are recorded with")
    scoring.add_argument("run_dirs", type=Path, nargs="+", metavar="RUN_DIR", help="a run directory; several compared")
    drawing = commands.add_parser("figures", help="an evaluated run's PNG figures into RUN_DIR/figures/")
    drawing.add_argument("run_dir", type=Path, metavar="RUN_DIR", help="an evaluated run directory")
    load = commands.add_parser("load", help="a complete run into schema extraction of the development database")
    load.add_argument("run_dir", type=Path, metavar="RUN_DIR", help="a complete run directory")
    load.add_argument("--current", action="store_true", help="make it its source's current run (selection all)")
    load.add_argument("--replace", action="store_true", help="replace the run if loaded before")
    ingest = commands.add_parser("ingest", help="check, run, evaluate and load; stops at the first failure")
    ingest.add_argument("--code-revision", required=True, help="the code revision the outputs are recorded with")
    ingest.add_argument("--all", action="store_true", help="every record of the corpus instead of the sample")
    ingest.add_argument("--pilot", type=Path, metavar="PILOT_JSON", help="the pilot's report, kept in the manifest")
    return parser


def _check_inputs(env: Mapping[str, str], ontology_dir: Path | None, compare_dir: Path | None) -> CheckInputs:
    return CheckInputs(
        ontology_dir=ontology_dir or paths.required_path(env, paths.ONTOLOGY_DIR_KEY),
        concepts_file=paths.required_path(env, paths.CONCEPTS_KEY),
        crosswalk_file=paths.required_path(env, paths.CROSSWALK_KEY),
        corpus_file=paths.optional_path(env, paths.CORPUS_KEY),
        adm1_file=paths.optional_path(env, paths.ADM1_KEY),
        adm2_file=paths.optional_path(env, paths.ADM2_KEY),
        districts_file=paths.optional_path(env, paths.DISTRICTS_KEY),
        compare_dir=compare_dir,
    )


def _run_inputs(env: Mapping[str, str]) -> RunInputs:
    return RunInputs(
        ontology_dir=paths.required_path(env, paths.ONTOLOGY_DIR_KEY),
        concepts_file=paths.required_path(env, paths.CONCEPTS_KEY),
        crosswalk_file=paths.required_path(env, paths.CROSSWALK_KEY),
        corpus_file=paths.required_path(env, paths.CORPUS_KEY),
        adm1_file=paths.required_path(env, paths.ADM1_KEY),
        adm2_file=paths.required_path(env, paths.ADM2_KEY),
        districts_file=paths.required_path(env, paths.DISTRICTS_KEY),
        output_dir=paths.output_dir(env),
    )


def _figures(run_dir: Path, rules: Mapping[str, Any]) -> int:
    """`figures`: 0 written, 1 without `metrics.json`; an unreadable input propagates (exit 2)."""
    try:
        written = write_figures(run_dir, rules)
    except NotEvaluated as exc:
        logger.error("%s", exc)
        return 1
    logger.info("figures written: %s", ", ".join(path.name for path in written))
    return 0


def _figures_after_evaluate(run_dirs: Sequence[Path], rules: Mapping[str, Any]) -> int:
    """Each evaluated run's figures; 4 when any failed, its `metrics.json` already written."""
    failed = 0
    for run_dir in run_dirs:
        try:
            write_figures(run_dir, rules)
        except (NotEvaluated, OSError, ValueError, KeyError, RuntimeError) as exc:
            logger.error("%s: metrics written, figures not (%s: %s)", run_dir.name, type(exc).__name__, exc)
            logger.error("  run: figures %s", run_dir)
            failed += 1
    return 4 if failed else 0


def _extract(arguments: argparse.Namespace, env: Mapping[str, str], ontology: tuple[Mapping, Sequence]) -> int:
    """`pilot`, `run` or `evaluate`: the inputs prepared and refused on any problem, then the work."""
    setup = prepare(_run_inputs(env), load_extraction_rules(), *ontology)
    if arguments.command == "evaluate":
        written = evaluate(setup, arguments.run_dirs, arguments.code_revision)
        logger.info("metrics written: %s", ", ".join(str(run_dir) for run_dir in written))
        return _figures_after_evaluate(written, setup.rules)
    if arguments.command == "pilot":
        written = run_pilot(setup, arguments.code_revision, OllamaChatModel, arguments.passes)
        logger.info("pilot written: %s", written)
        return 0
    if arguments.resume:
        logger.info("run resumed: %s", resume_run(setup, arguments.resume, arguments.code_revision, OllamaChatModel))
        return 0
    logger.info("run written: %s", _new_run(arguments, setup))
    return 0


def _new_run(arguments: argparse.Namespace, setup: Setup) -> Path:
    """`run` without `--resume`: the sample or every record, with the pilot's report if given."""
    selection = all_selection(setup) if arguments.all else sample_selection(setup)
    pilot: Any = json.loads(arguments.pilot.read_text(encoding="utf-8")) if arguments.pilot else None
    if pilot is None:
        logger.warning("no --pilot: the manifest records the thinking choice without the pilot's numbers")
    return start_run(setup, selection, arguments.code_revision, OllamaChatModel, pilot)


CONTINUE = "(cd landrelease-llm && .venv/bin/python -m landrelease_llm.extraction {})"


def _stop(step: str, code: int, commands: Sequence[str]) -> int:
    """`ingest` stopped at `step` with its exit code; the commands to continue, in order."""
    logger.error("ingest stopped at %s, exit %d", step, code)
    if commands:
        logger.info("to continue:")
    for line in commands:
        logger.info("  %s", CONTINUE.format(line))
    return code


def _dirs(directory: Path) -> set[Path]:
    return set(directory.iterdir()) if directory.exists() else set()


def _started(arguments: argparse.Namespace, setup: Setup) -> int:
    _new_run(arguments, setup)
    return 0


def _evaluated(setup: Setup, run_dir: Path, revision: str) -> int:
    evaluate(setup, [run_dir], revision)
    return _figures_after_evaluate([run_dir], setup.rules)


def _ingest(arguments: argparse.Namespace, env: Mapping[str, str], ontology: tuple[Mapping, Sequence]) -> int:
    """`check`, `run`, `evaluate`, `load`, each as its command; stopped at the first failure."""
    rules, revision = load_extraction_rules(), arguments.code_revision
    code = run_check(_check_inputs(env, None, None), rules, *ontology)
    if code:
        return _stop("check", code, ())
    setup = prepare(_run_inputs(env), rules, *ontology)
    before = _dirs(setup.inputs.output_dir)
    code = _exit_code(lambda: _started(arguments, setup))
    made = sorted(_dirs(setup.inputs.output_dir) - before)
    if not made:
        return _stop("run", code, ())
    run_dir, current = made[0], " --current" if arguments.all else ""
    resume, again, figures, load = (
        f"run --code-revision {revision} --resume {run_dir}",
        f"evaluate --code-revision {revision} {run_dir}",
        f"figures {run_dir}",
        f"load {run_dir}{current}",
    )
    if code:
        return _stop("run", code, (resume, again, load))
    code = _exit_code(lambda: _evaluated(setup, run_dir, revision))
    if code:
        return _stop("evaluate", code, (figures if code == 4 else again, load))
    options = frozenset({Option.CURRENT}) if arguments.all else frozenset()
    code = _exit_code(lambda: load_command(require_dev_url(env), run_dir, setup.rules, options))
    if code:
        return _stop("load", code, (load,))
    logger.info("ingest done: %s", run_dir)
    return 0


def _command(arguments: argparse.Namespace) -> int:
    if arguments.command == "figures":
        return _figures(arguments.run_dir, load_extraction_rules())
    env = read_env_file()
    if arguments.command == "load":
        flags = ((Option.REPLACE, arguments.replace), (Option.CURRENT, arguments.current))
        options = frozenset(option for option, given in flags if given)
        return load_command(require_dev_url(env), arguments.run_dir, load_extraction_rules(), options)
    ontology = load_rules()
    if arguments.command == "check":
        inputs = _check_inputs(env, arguments.ontology_dir, arguments.compare)
        return run_check(inputs, load_extraction_rules(), *ontology)
    if arguments.command == "ingest":
        return _ingest(arguments, env, ontology)
    return _extract(arguments, env, ontology)


def _exit_code(step: Callable[[], int]) -> int:
    """A command's or a step's exit code, its exceptions mapped: 1 refused, 3 the model, 2 an input."""
    try:
        return step()
    except RunRefused as refused:
        for problem in refused.problems:
            logger.error("  %s", problem)
        count = len(refused.problems)
        logger.error("%d problem(s) stop the run; the check command lists them with their context", count)
        return 1
    except ChatError as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        return 3
    except FileNotFoundError as exc:
        logger.error("not found: %s", Path(str(exc.filename)).name)
    except (ConfigError, ValueError, KeyError) as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    arguments = _parser().parse_args(argv)
    return _exit_code(lambda: _command(arguments))


if __name__ == "__main__":
    sys.exit(main())

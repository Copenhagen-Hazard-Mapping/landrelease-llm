# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The extraction's commands (P5b) — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.extraction check [--ontology-dir DIR] [--compare DIR])

`check` is read-only: it reads the tree in `--ontology-dir` (default `EXTRACT_ONTOLOGY_DIR`), the owner's concepts
file (`EXTRACT_CONCEPTS_FILE`) and crosswalk (`EXTRACT_CROSSWALK_FILE`), and, when set, the boundary files
(`GAZETTEER_ADM1_FILE`, `GAZETTEER_ADM2_FILE`), the owner's district table (`GAZETTEER_DISTRICTS_FILE`) and the
corpus (`EXTRACT_CORPUS_FILE`). Exit 0: nothing stops a run; 1: something does, listed at the end; 2: an input
could not be read. The run commands follow in group 3.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from landrelease_llm.database import ConfigError, read_env_file
from landrelease_llm.extraction import paths
from landrelease_llm.extraction.check import CheckInputs, run_check
from landrelease_llm.extraction.client import load_extraction_rules
from landrelease_llm.ontology.rules import load_rules

logger = logging.getLogger("landrelease_llm.extraction")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m landrelease_llm.extraction")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="read-only: the tree, the concepts file, the crosswalk, the inputs")
    check.add_argument("--ontology-dir", type=Path, help="the tree to check (default: EXTRACT_ONTOLOGY_DIR)")
    check.add_argument("--compare", type=Path, help="a second tree, compared with the first by stable ID")
    return parser


def _inputs(arguments: argparse.Namespace) -> CheckInputs:
    env = read_env_file()
    return CheckInputs(
        ontology_dir=arguments.ontology_dir or paths.required_path(env, paths.ONTOLOGY_DIR_KEY),
        concepts_file=paths.required_path(env, paths.CONCEPTS_KEY),
        crosswalk_file=paths.required_path(env, paths.CROSSWALK_KEY),
        corpus_file=paths.optional_path(env, paths.CORPUS_KEY),
        adm1_file=paths.optional_path(env, paths.ADM1_KEY),
        adm2_file=paths.optional_path(env, paths.ADM2_KEY),
        districts_file=paths.optional_path(env, paths.DISTRICTS_KEY),
        compare_dir=arguments.compare,
    )


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    arguments = _parser().parse_args(argv)
    try:
        ontology_rules, exceptions = load_rules()
        return run_check(_inputs(arguments), load_extraction_rules(), ontology_rules, exceptions)
    except FileNotFoundError as exc:
        logger.error("not found: %s", Path(str(exc.filename)).name)
    except (ConfigError, ValueError, KeyError) as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
    return 2


if __name__ == "__main__":
    sys.exit(main())

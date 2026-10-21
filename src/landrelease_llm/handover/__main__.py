# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The handover commands (P6) — run by the owner.

    (cd landrelease-llm && .venv/bin/python -m landrelease_llm.handover aoav RUN_DIR --precision VALUE...
        --code-revision REV)

`aoav` reads `RUN_DIR`'s `manifest.json` and `extraction.csv`, the corpus (`EXTRACT_CORPUS_FILE`) and the owner's
classes file (`EXPORT_CLASSES_FILE`), and writes `aoav_mine.geojson` and `aoav_any.geojson` into `EXPORT_LAYER_DIR`,
which is refused inside the repository. Exit 0: written; 1: refused, nothing written, every problem listed; 2: an
input could not be read, or a key is unset or names a place inside the repository.
"""

import argparse
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from landrelease_llm.database import ConfigError, read_env_file
from landrelease_llm.extraction import paths
from landrelease_llm.extraction.problems import RunRefused
from landrelease_llm.handover.aoav import ExportInputs, export

logger = logging.getLogger("landrelease_llm.handover")

LAYER_DIR_KEY = "EXPORT_LAYER_DIR"
CLASSES_KEY = "EXPORT_CLASSES_FILE"


def layer_dir(env: Mapping[str, str]) -> Path:
    """The directory the layers are written into, from `.env`; refused if absent or inside the repository."""
    directory = paths.required_path(env, LAYER_DIR_KEY)
    if directory.resolve().is_relative_to(paths.REPOSITORY.resolve()):
        raise ConfigError(f"{LAYER_DIR_KEY} {directory} is inside the repository; layers are derived from records")
    return directory


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m landrelease_llm.handover")
    commands = parser.add_subparsers(dest="command", required=True)
    aoav = commands.add_parser("aoav", help="the AOAV point layers for LandRelease, from one complete run")
    aoav.add_argument("run_dir", type=Path, metavar="RUN_DIR", help="a complete extraction run's directory")
    aoav.add_argument("--precision", nargs="+", required=True, help="the location precisions kept, e.g. city-centroid")
    aoav.add_argument("--code-revision", required=True, help="this repository's revision, recorded in the layers")
    return parser


def _aoav(arguments: argparse.Namespace) -> int:
    env = read_env_file()
    inputs = ExportInputs(
        run_dir=arguments.run_dir,
        corpus=paths.required_path(env, paths.CORPUS_KEY),
        classes_file=paths.required_path(env, CLASSES_KEY),
        layer_dir=layer_dir(env),
        precision=tuple(arguments.precision),
        code_revision=arguments.code_revision,
    )
    written = export(inputs)
    logger.info("export done: %s", ", ".join(path.name for path in written))
    return 0


def _exit_code(step: Callable[[], int]) -> int:
    """The command's exit code, its exceptions mapped: 1 refused, 2 an input."""
    try:
        return step()
    except RunRefused as refused:
        for problem in refused.problems:
            logger.error("  %s", problem)
        logger.error("%d problem(s) stop the export; nothing was written", len(refused.problems))
        return 1
    except FileNotFoundError as exc:
        logger.error("not found: %s", Path(str(exc.filename)).name)
    except (ConfigError, ValueError, KeyError) as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    arguments = _parser().parse_args(argv)
    return _exit_code(lambda: _aoav(arguments))


if __name__ == "__main__":
    sys.exit(main())

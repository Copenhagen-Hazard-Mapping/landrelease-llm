# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""F2 (owner, 2026-10-06): `alembic upgrade` printed nothing — `alembic.ini` has no logging sections and the
environment installed no handler, so Alembic's INFO lines were never emitted.

`migrations/env.py` is run as Alembic runs it, with its context in offline mode, which the environment refuses right
after its logging is set up — so no database is reached.
"""

import logging
import runpy
from pathlib import Path

import pytest
from alembic import context

ENV = Path(__file__).resolve().parents[1] / "migrations" / "env.py"


def _run_env(monkeypatch: pytest.MonkeyPatch, handlers: list[logging.Handler]) -> None:
    monkeypatch.setattr(logging.root, "handlers", handlers)
    monkeypatch.setattr(logging.root, "level", logging.WARNING)
    monkeypatch.setattr(logging.getLogger("alembic"), "level", logging.NOTSET)
    monkeypatch.setattr(context, "is_offline_mode", lambda: True, raising=False)
    with pytest.raises(RuntimeError, match="offline mode is not supported"):
        runpy.run_path(str(ENV))


def test_the_environment_installs_a_handler_so_alembics_info_lines_are_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    _run_env(monkeypatch, [])

    assert len(logging.root.handlers) == 1
    assert logging.getLogger("alembic.runtime.migration").isEnabledFor(logging.INFO)


def test_a_handler_already_configured_is_left_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    mine = logging.NullHandler()

    _run_env(monkeypatch, [mine])

    assert logging.root.handlers == [mine]
    assert logging.root.level == logging.WARNING

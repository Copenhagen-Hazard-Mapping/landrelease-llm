# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The launch script `scripts/run_ui.sh` and the repository's Streamlit configuration (owner, 2026-10-12).

The script runs in a temporary copy of the repository layout, with stand-ins for `git` (on `PATH`) and for
`.venv/bin/python`, which records its working directory, the variables and its arguments. No git, no Streamlit server.
"""

import os
import stat
import subprocess
import tomllib
from pathlib import Path

import pytest
import streamlit.config

REPO = Path(__file__).resolve().parents[1]
FAKE_GIT = """#!/bin/sh
if [ -n "$FAKE_GIT_FAIL" ]; then exit 128; fi
case "$1" in
  rev-parse) echo abc1234 ;;
  status) printf '%s' "$FAKE_GIT_STATUS" ;;
esac
"""
FAKE_PYTHON = """#!/bin/sh
{
  echo "cwd=$(pwd)"
  echo "LANDRELEASE_CODE_REVISION=$LANDRELEASE_CODE_REVISION"
  echo "HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
  echo "args=$*"
} > "$FAKE_RECORD"
"""


def _executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def layout(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    _executable(root / "scripts" / "run_ui.sh", (REPO / "scripts" / "run_ui.sh").read_text())
    _executable(root / ".venv" / "bin" / "python", FAKE_PYTHON)
    _executable(tmp_path / "bin" / "git", FAKE_GIT)
    return root


def _launch(layout: Path, **variables: str) -> tuple[subprocess.CompletedProcess, dict[str, str]]:
    record = layout.parent / "record.txt"
    environ = {key: value for key, value in os.environ.items() if key != "HF_HUB_OFFLINE"}
    environ |= {"PATH": f"{layout.parent / 'bin'}:/usr/bin:/bin", "FAKE_RECORD": str(record)} | variables
    elsewhere = layout.parent  # started from outside the repository: the script finds its own root
    result = subprocess.run(
        ["/bin/bash", str(layout / "scripts" / "run_ui.sh"), "--server.port", "8502"],
        cwd=elsewhere,
        env=environ,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,  # the exit status is asserted by each test
    )
    seen = dict(line.split("=", 1) for line in record.read_text().splitlines()) if record.exists() else {}
    return result, seen


def test_a_clean_tree_gives_the_short_revision_and_streamlit_starts_from_the_repository(layout: Path) -> None:
    result, seen = _launch(layout, FAKE_GIT_STATUS="")
    assert result.returncode == 0, result.stderr
    assert seen == {
        "cwd": str(layout.resolve()),
        "LANDRELEASE_CODE_REVISION": "abc1234",
        "HF_HUB_OFFLINE": "1",
        "args": "-m streamlit run src/landrelease_llm/ui/app.py --server.port 8502",
    }


def test_a_dirty_tree_appends_dirty(layout: Path) -> None:
    _, seen = _launch(layout, FAKE_GIT_STATUS=" M src/landrelease_llm/answer/llm.py\n")
    assert seen["LANDRELEASE_CODE_REVISION"] == "abc1234-dirty"


def test_an_explicit_hub_offline_value_is_kept(layout: Path) -> None:
    _, seen = _launch(layout, FAKE_GIT_STATUS="", HF_HUB_OFFLINE="0")
    assert seen["HF_HUB_OFFLINE"] == "0"


def test_without_a_revision_from_git_nothing_starts(layout: Path) -> None:
    result, seen = _launch(layout, FAKE_GIT_FAIL="1")
    assert result.returncode != 0
    assert seen == {}


def test_the_repository_configuration_binds_to_loopback_headless_without_usage_statistics() -> None:
    """And (owner, 2026-10-12, 5b) no file watcher — its scan of transformers filled the terminal with tracebacks —
    and no developer menu or "Deploy" button; both option names and values as `streamlit config show` documents."""
    config = tomllib.loads((REPO / ".streamlit" / "config.toml").read_text())
    assert config == {
        "server": {
            "address": "127.0.0.1",
            "headless": True,
            "fileWatcherType": "none",
            "allowedHosts": ["localhost", "127.0.0.1", "::1"],  # M-27: exactly the loopback names
        },
        "browser": {"gatherUsageStats": False},
        "client": {"toolbarMode": "minimal", "showErrorDetails": "none"},  # M-04: no traceback in the browser
    }
    known = streamlit.config.get_config_options()
    assert all(f"{section}.{name}" in known for section, names in config.items() for name in names)

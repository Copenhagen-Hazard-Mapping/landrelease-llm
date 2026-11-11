# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The server settings the interface starts with (M-04, M-27): `ui/serving.py`, its use by both entry files, and
Streamlit's own Host and Origin checks under the repository's `.streamlit/config.toml`.

No server, no browser, no network: the settings are stand-ins for `st.get_option`, and Streamlit's checks run in a
child process started in the repository, as `scripts/run_ui.sh` starts Streamlit, on a rebinding Host only, which
Streamlit refuses before any lookup.
"""

import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from landrelease_llm.ui import serving

REPO = Path(__file__).resolve().parents[1]
UI = REPO / "src" / "landrelease_llm" / "ui"
#: The repository's settings, as `.streamlit/config.toml` gives them.
SERVED = {
    "server.address": "127.0.0.1",
    "server.allowedHosts": ["localhost", "127.0.0.1", "::1"],
    "server.enableCORS": True,
    "server.enableXsrfProtection": True,
    "server.enableAgentApi": False,
}


def _options(**changes: Any) -> Callable[[str], Any]:
    values = SERVED | {f"server.{key}": value for key, value in changes.items()}
    return lambda key: values[key]


def _child(code: str) -> subprocess.CompletedProcess:
    """`code` in a child Python started in the repository, where Streamlit reads `.streamlit/config.toml`."""
    return subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60, check=True
    )


def test_the_repository_settings_pass() -> None:
    assert serving.refusal(_options()) is None


@pytest.mark.parametrize("address", ["localhost", "::1"])
def test_every_loopback_address_passes(address: str) -> None:
    assert serving.refusal(_options(address=address)) is None


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"address": "0.0.0.0"}, "server.address"),
        ({"address": None}, "server.address"),  # unset: Streamlit listens on every interface (M-04)
        ({"address": "192.0.2.10"}, "server.address"),
        ({"allowedHosts": []}, "server.allowedHosts"),  # Streamlit's default: any Host (M-27)
        ({"allowedHosts": ["*"]}, "server.allowedHosts"),
        ({"allowedHosts": ["localhost", "app.example.org"]}, "server.allowedHosts"),
        ({"enableCORS": False}, "server.enableCORS"),
        ({"enableXsrfProtection": False}, "server.enableXsrfProtection"),
        ({"enableAgentApi": True}, "server.enableAgentApi"),
    ],
)
def test_a_setting_that_opens_the_interface_beyond_loopback_is_refused_naming_it(
    changes: dict[str, Any], named: str
) -> None:
    refused = serving.refusal(_options(**changes))
    assert refused is not None and refused.startswith(named)


@pytest.mark.parametrize("entry", ["app.py", "entry.py"])
def test_both_entry_files_refuse_to_start_on_a_non_loopback_address(
    monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """Before anything else: no `.env` read, no model checked, no page offered."""
    real = st.get_option
    monkeypatch.setattr(st, "get_option", lambda key: "0.0.0.0" if key == "server.address" else real(key))
    page = AppTest.from_file(str(UI / entry), default_timeout=30).run()
    assert not page.exception
    assert page.error[0].value.startswith("Not started: server.address")
    assert len(page.chat_input) == 0


def test_streamlit_resolves_the_repository_settings_from_the_repository() -> None:
    """The values Streamlit itself reads from `.streamlit/config.toml`, started where `scripts/run_ui.sh` starts it."""
    code = (
        "from streamlit import config; config.get_config_options(force_reparse=True); "
        f"print(repr([config.get_option(key) for key in {sorted(SERVED)!r}]), "
        "config.get_option('client.showErrorDetails'))"
    )
    result = _child(code)
    values, details = result.stdout.rsplit(" ", 1)
    assert values == repr([SERVED[key] for key in sorted(SERVED)])
    assert details.strip() == "none"


def test_under_the_repository_settings_streamlit_refuses_a_rebinding_host() -> None:
    """M-27: a page whose domain was rebound to 127.0.0.1 sends its own name as Host and Origin; refused. The loopback
    names stay allowed. `is_host_allowed` is public from Streamlit 1.67; `_is_origin_allowed` is not, so its part pins
    1.67's behaviour."""
    code = (
        "from streamlit import config; config.get_config_options(force_reparse=True); "
        "from streamlit.web.server.starlette.starlette_websocket import is_host_allowed, _is_origin_allowed; "
        "hosts = ('rebind.example:8501', 'localhost:8501', '127.0.0.1:8501', '[::1]:8501'); "
        "print([is_host_allowed(h) for h in hosts], "
        "_is_origin_allowed('http://rebind.example:8501', 'rebind.example:8501'))"
    )
    result = _child(code)
    assert result.stdout.strip() == "[False, True, True, True] False"


def test_the_guard_reads_command_line_flags_over_the_repository_settings() -> None:
    """`streamlit run app.py --server.<key>=<value>`, as `scripts/run_ui.sh "$@"` passes them: Streamlit's own command
    lays the flags over the config file, and the guard refuses what they switch. `bootstrap.run` is replaced, so no
    server starts and no port is bound; `streamlit.web.cli.main` and `bootstrap.run` are not public API, so this pins
    Streamlit 1.67's behaviour and may need updating on an upgrade."""
    code = textwrap.dedent(
        """
        from unittest import mock
        from click.testing import CliRunner
        import streamlit as st
        from streamlit.web import bootstrap, cli
        from landrelease_llm.ui import serving

        seen = []
        def run(*args):
            seen.append(str(serving.refusal(st.get_option)).split(" ")[0])
        flags = ([], ["--server.enableXsrfProtection=false"], ["--server.enableCORS=false"],
                 ["--server.address=0.0.0.0"], ["--server.allowedHosts=*"], ["--server.enableAgentApi=true"])
        with mock.patch.object(bootstrap, "run", run):
            for given in flags:
                CliRunner().invoke(cli.main, ["run", "src/landrelease_llm/ui/app.py", *given], catch_exceptions=False)
        print(seen)
        """
    )
    result = _child(code)
    assert result.stdout.strip() == repr(
        [
            "None",
            "server.enableXsrfProtection",
            "server.enableCORS",
            "server.address",
            "server.allowedHosts",
            "server.enableAgentApi",
        ]
    )

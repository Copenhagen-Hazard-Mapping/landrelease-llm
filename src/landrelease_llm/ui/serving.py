# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The Streamlit server settings the interface starts with (M-04, M-27). Both entry files, `app.py` and `entry.py`,
refuse to start unless:

- `server.address` is a loopback address. `.streamlit/config.toml` sets it, but Streamlit reads that file from the
  working directory only; elsewhere it listens on every interface (M-04).
- `server.allowedHosts` names loopback hosts only, and at least one. Streamlit's default, an empty list, accepts any
  Host header, so a page whose domain was rebound to 127.0.0.1 reaches the interface (DNS rebinding, M-27).
- `server.enableCORS` and `server.enableXsrfProtection` are on, as Streamlit's defaults are.
- `server.enableAgentApi` is off (Streamlit 1.67): with it on, any program that sends no `Origin` header could drive
  the interface over HTTP, without a login.

The interface has no login (SECURITY.md); these settings and the SSH tunnel are what keep it to its owner.
"""

from collections.abc import Callable
from typing import Any

from landrelease_llm.database import LOOPBACK_HOSTS

ADDRESS = "server.address"
ALLOWED_HOSTS = "server.allowedHosts"
PROTECTIONS = ("server.enableCORS", "server.enableXsrfProtection")
AGENT_API = "server.enableAgentApi"


def refusal(get_option: Callable[[str], Any]) -> str | None:
    """Why the interface may not start with the settings `get_option` reads (`st.get_option`), naming the setting
    first; None when it may."""
    address = get_option(ADDRESS)
    if address not in LOOPBACK_HOSTS:
        loopback = ", ".join(sorted(LOOPBACK_HOSTS))
        return f"{ADDRESS} is {address!r}, not loopback ({loopback}); start the interface with scripts/run_ui.sh"
    hosts = list(get_option(ALLOWED_HOSTS) or [])
    if not hosts or not set(hosts) <= LOOPBACK_HOSTS:
        return f"{ALLOWED_HOSTS} is {hosts!r}; it must name loopback hosts only, as .streamlit/config.toml does"
    for name in PROTECTIONS:
        if not get_option(name):
            return f"{name} is off; the interface starts only with it on"
    if get_option(AGENT_API):
        return f"{AGENT_API} is on; the interface serves browsers only"
    return None

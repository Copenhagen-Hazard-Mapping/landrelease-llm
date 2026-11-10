# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Test isolation (M-17), used by `conftest.py`: no network, no developer `.env`, no production URL.

- **Sockets.** A test not marked `db` may open no internet socket at all, loopback included; a `db` test may reach
  loopback only. AF_UNIX stays allowed. A DNS lookup is refused for anything but a loopback name or an IP literal.
  A refusal is `pytest.fail`, a `BaseException`, and is also recorded, so a refusal the code swallows still fails
  the test afterwards.
- **Environment.** The Mistral key, every proxy variable, the libpq variables that would reach another server, and
  `DATABASE_URL` are removed for the whole session.
- **`.env`.** `db` tests read a private copy holding only the two test-database keys, refused unless both URLs pass
  the test guard (loopback, port 5433, `*_test`) and neither names the database `DATABASE_URL` names.

The pattern of landrelease's `tests/conftest.py` guard, written for this repository.
"""

import functools
import ipaddress
import os
import socket
import stat
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict

from landrelease_llm.database import (
    TEST_ADMIN_URL_KEY,
    TEST_URL_KEY,
    ConfigError,
    GuardError,
    read_env_file,
    require_test_url,
)

LOOPBACK_NAMES = frozenset({"localhost", "localhost."})
INTERNET = (socket.AF_INET, socket.AF_INET6)
#: Removed for the whole session, besides every `*_proxy` variable in any case.
REMOVED_VARIABLES = ("MISTRAL_API_KEY", "PGHOST", "PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE", "DATABASE_URL")
#: The only `.env` keys a `db` test sees, by explicit allowlist.
TEST_DATABASE_KEYS = (TEST_URL_KEY, TEST_ADMIN_URL_KEY)
PRODUCTION_KEY = "DATABASE_URL"
LOOKUPS = ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr")


class IsolationError(RuntimeError):
    """The test setup refuses to run `db` tests; the message names keys, never a value."""


@dataclass
class Guard:
    """The session's isolation state: whether the running test may reach loopback, every refusal, and the database
    `DATABASE_URL` named before it was removed (or why it could not be read). The URL itself is not kept."""

    loopback_allowed: bool = False
    refused: list[str] = field(default_factory=list)
    production: str | None = None
    production_error: str | None = None


def _ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _is_loopback(host: str) -> bool:
    ip = _ip_literal(host)
    return host.lower() in LOOPBACK_NAMES if ip is None else ip.is_loopback


def connection_allowed(family: int, address: object, loopback_allowed: bool) -> bool:
    """True for a non-internet socket (AF_UNIX), and for loopback while `loopback_allowed`; False otherwise."""
    if family not in INTERNET:
        return True
    return loopback_allowed and isinstance(address, tuple) and _is_loopback(str(address[0]))


def needs_no_dns(host: str | bytes | None) -> bool:
    """True for no host at all, a loopback name and an IP literal: none of them is a question for a name server."""
    if not host:
        return True
    name = host.decode("ascii", "replace") if isinstance(host, bytes) else host
    return name.lower() in LOOPBACK_NAMES or _ip_literal(name) is not None


def _refuse(guard: Guard, target: object, what: str) -> None:
    guard.refused.append(str(target))
    pytest.fail(f"a test opened {what} {target}")


def guarded_connect(connect: Callable, guard: Guard) -> Callable:
    """`socket.socket.connect` or `connect_ex`, refusing what `connection_allowed` refuses."""

    @functools.wraps(connect)
    def guarded(sock: socket.socket, address: object) -> object:
        if not connection_allowed(sock.family, address, guard.loopback_allowed):
            _refuse(guard, address, "a connection to")
        return connect(sock, address)

    return guarded


def guarded_lookup(lookup: Callable, guard: Guard) -> Callable:
    """A `socket` lookup function, refusing a host that `needs_no_dns` does not exempt."""

    @functools.wraps(lookup)
    def guarded(host: str | bytes | None, *args: object, **kwargs: object) -> object:
        if not needs_no_dns(host):
            _refuse(guard, host, "a DNS lookup of")
        return lookup(host, *args, **kwargs)

    return guarded


def removed_variables(environ: Mapping[str, str]) -> list[str]:
    """The names in `environ` the session removes."""
    return [name for name in environ if name in REMOVED_VARIABLES or name.lower().endswith("_proxy")]


def production_database(environ: Mapping[str, str]) -> str | None:
    """The database `DATABASE_URL` names, or None when it is unset; read for the comparison only."""
    url = environ.get(PRODUCTION_KEY)
    if not url:
        return None
    try:
        return conninfo_to_dict(url).get("dbname")
    except psycopg.ProgrammingError:
        raise IsolationError(f"{PRODUCTION_KEY} cannot be parsed; db tests refused") from None


def _guarded_test_url(env: Mapping[str, str], key: str) -> str:
    try:
        return require_test_url(env, key)
    except (ConfigError, GuardError) as error:
        raise IsolationError(f"db tests refused: {key}: {error}") from None
    except psycopg.ProgrammingError:
        raise IsolationError(f"db tests refused: {key} cannot be parsed") from None


def select_test_database_values(env: Mapping[str, str], production: str | None) -> dict[str, str]:
    """The two test-database keys of `env`, each guarded, and refused if one names the `production` database."""
    values = {key: _guarded_test_url(env, key) for key in TEST_DATABASE_KEYS}
    for key, url in values.items():
        if production is not None and conninfo_to_dict(url).get("dbname") == production:
            raise IsolationError(f"db tests refused: {key} names the database {PRODUCTION_KEY} names")
    return values


def write_private_env(values: Mapping[str, str]) -> Path:
    """`values` as a `.env` file of mode 0600 in the system temp directory; the caller deletes it.

    Each value is single-quoted, which `python-dotenv` reads literally; a value it could not hold that way is
    refused. The file is read back and must give exactly `values`.
    """
    if any("'" in value or "\n" in value for value in values.values()):
        raise IsolationError("db tests refused: a test-database URL holds a quote or a line break")
    descriptor, name = tempfile.mkstemp(prefix="landrelease-llm-test-", suffix=".env")
    path = Path(name)
    os.fchmod(descriptor, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.writelines(f"{key}='{value}'\n" for key, value in values.items())
    if read_env_file(path) != dict(values):
        path.unlink()
        raise IsolationError("db tests refused: the private copy of the test-database keys does not read back")
    return path

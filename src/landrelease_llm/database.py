# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Where connection URLs come from, and the guards in front of every local connection.

The test, development and interface URLs come from `.env` and name the owner's local test container only:
loopback host, port 5433. The test guard admits only a database whose name ends in `_test`; the
local guard admits, besides those, exactly the persistent development database
`landrelease_llm_dev` (P2). The test setup uses the test guard, so it can never create or drop the
development database. The production URL comes only from the process environment, set by the
owner for the production steps.

This module opens no connection and never writes to the process environment. Error messages name the offending host,
port or database but no part of the password: a URL libpq cannot parse is refused without libpq's text, which quotes
what it could not read (M-26). The test and local guards also refuse when the process environment sets a libpq
variable that would reach another server (`PGHOST`, `PGHOSTADDR`, `PGSERVICE`, `PGSERVICEFILE`, M-07): libpq fills
what the URL leaves out from it, so the URL alone would not say where a connection goes.
"""

import ipaddress
import os
import re
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from psycopg import ProgrammingError
from psycopg.conninfo import conninfo_to_dict

TEST_URL_KEY = "TEST_DATABASE_URL"
TEST_ADMIN_URL_KEY = "TEST_ADMIN_DATABASE_URL"
PRODUCTION_URL_KEY = "DATABASE_URL"
PRODUCTION_TARGET = "production"
DEV_URL_KEY = "DEV_DATABASE_URL"
DEV_TARGET = "dev"
DEV_DATABASE_NAME = "landrelease_llm_dev"
UI_URL_KEY = "UI_DATABASE_URL"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
ENV_EXAMPLE = ENV_FILE.with_name(".env.example")

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
TEST_PORT = "5433"
TEST_DATABASE_SUFFIX = "_test"
# libpq parameters that would reach a server other than the one `host` names.
REFUSED_PARAMETERS = ("hostaddr", "service")
# The same, as libpq reads them from the process environment (M-07).
REFUSED_VARIABLES = ("PGHOST", "PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE")


class GuardError(ValueError):
    """A URL that does not name the local test container."""


class ConfigError(ValueError):
    """A connection setting that is missing or in the wrong place."""


def _check_environment() -> None:
    """Refuse a libpq variable in the process environment that could reach another server; named, never its value."""
    for name in REFUSED_VARIABLES:
        if os.environ.get(name):
            raise GuardError(f"{name} is set in the process environment and could reach another server; unset it")


def guard_hostaddr(hostaddr: str) -> None:
    """Refuse an open connection whose server address (libpq's `hostaddr`) is not a loopback address (M-07)."""
    try:
        loopback = ipaddress.ip_address(hostaddr).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise GuardError(f"the connection reached address '{hostaddr}', which is not loopback")


def _check_host(params: Mapping[str, str]) -> None:
    for name in REFUSED_PARAMETERS:
        if name in params:
            raise GuardError(f"test URL sets '{name}', which could reach another server; remove it")
    host = params.get("host")
    if host is None:
        raise GuardError("test URL names no host; name localhost, 127.0.0.1 or ::1 explicitly")
    if host not in LOOPBACK_HOSTS:
        raise GuardError(f"test URL host '{host}' is not loopback; use localhost, 127.0.0.1 or ::1")


def _check_port(params: Mapping[str, str]) -> None:
    port = params.get("port")
    if port is None:
        raise GuardError(f"test URL names no port; name port {TEST_PORT} explicitly")
    if port != TEST_PORT:
        raise GuardError(f"test URL port '{port}' is not the local test container's port {TEST_PORT}")


def _check_database(params: Mapping[str, str]) -> None:
    name = params.get("dbname")
    if name is None:
        raise GuardError("test URL names no database; name one ending in '_test' explicitly")
    if not name.endswith(TEST_DATABASE_SUFFIX):
        raise GuardError(f"test URL database '{name}' does not end in '{TEST_DATABASE_SUFFIX}'")


def _parsed(url: str, which: str) -> dict[str, str]:
    """`url` as libpq reads it; refused without libpq's text, which quotes the part it cannot read (M-26)."""
    try:
        return conninfo_to_dict(url)
    except ProgrammingError:
        raise GuardError(f"{which} cannot be parsed") from None


def guard_test_url(url: str) -> None:
    """Refuse a URL that is not the local test container: loopback host, port 5433, `*_test`.

    The URL is parsed by libpq, so a host given in the query string or a host list is judged as
    libpq would connect. Host, port and database must each be explicit: an omitted one would be
    filled from `PGHOST`, `PGPORT` or `PGDATABASE`.
    """
    _check_environment()
    params = _parsed(url, "test URL")
    _check_host(params)
    _check_port(params)
    _check_database(params)


def _check_local_database(params: Mapping[str, str]) -> None:
    name = params.get("dbname")
    if name is None:
        raise GuardError(f"local URL names no database; name '{DEV_DATABASE_NAME}' or one ending in '_test'")
    if name != DEV_DATABASE_NAME and not name.endswith(TEST_DATABASE_SUFFIX):
        raise GuardError(
            f"local URL database '{name}' is neither '{DEV_DATABASE_NAME}' nor ends in '{TEST_DATABASE_SUFFIX}'"
        )


def guard_local_url(url: str) -> None:
    """Refuse a URL that is not the local test container's development or a test database.

    Loopback host and port 5433 as for `guard_test_url`; the database is `landrelease_llm_dev` or
    ends in `_test`. Never used by the test setup, which keeps `guard_test_url`.
    """
    _check_environment()
    params = _parsed(url, "local URL")
    _check_host(params)
    _check_port(params)
    _check_local_database(params)


def guard_connection(host: str | None, port: int | str | None, dbname: str | None) -> None:
    """Refuse an open connection that is not the local test container, judged by what it is
    connected to (libpq's `ConnectionInfo`), not by the URL it was opened with.
    """
    given = {"host": host, "port": port, "dbname": dbname}
    params = {key: str(value) for key, value in given.items() if value is not None}
    _check_host(params)
    _check_port(params)
    _check_database(params)


_KEY_INSIDE = re.compile(r"[A-Z][A-Z0-9_]*=")
_EXAMPLE_KEY = re.compile(r"^([A-Z][A-Z0-9_]*)=", re.MULTILINE)


def documented_keys(example: Path = ENV_EXAMPLE) -> frozenset[str]:
    """The keys `.env.example` sets; none when it is absent."""
    if not example.is_file():
        return frozenset()
    return frozenset(_EXAMPLE_KEY.findall(example.read_text(encoding="utf-8")))


def _merged_key(value: str, documented: frozenset[str]) -> str | None:
    """Why `value` looks like it holds another key, naming the key only when `.env.example` documents it, so no part
    of a password is named (M-26); None when it holds none."""
    named = sorted(key for key in documented if f"{key}=" in value)
    if named:
        return f"another key, {named[0]}"
    return "what looks like another key (not named)" if _KEY_INSIDE.search(value) else None


def read_env_file(path: Path | None = None) -> dict[str, str]:
    """Return the keys of `.env` (`path`, by default `ENV_FILE` as it is at the call) that have a value; an absent
    file gives an empty mapping.

    Refuses a file holding `DATABASE_URL`: the production URL belongs in the owner's shell only. Refuses a value that
    holds another key (`NAME=`): a line appended without a line break before it (owner, 2026-10-06). The message
    names the value's key, and the other key only when `.env.example` documents it, so an upper-case run with `=` in
    a password is not shown (M-26). Lower-case URL parameters (`?sslmode=require`) are not keys.
    """
    path = ENV_FILE if path is None else path
    values = dotenv_values(path)
    if PRODUCTION_URL_KEY in values:
        raise ConfigError(f"{path.name} holds {PRODUCTION_URL_KEY}; remove it — it is set only in the owner's shell")
    documented = documented_keys()
    for key, value in values.items():
        merged = _merged_key(value or "", documented)
        if merged:
            raise ConfigError(f"{path.name}: the value of {key} holds {merged}; a line break is missing before it")
    return {key: value for key, value in values.items() if value is not None}


def require_test_url(env: Mapping[str, str], key: str) -> str:
    """Return the test URL under `key`, guarded; refuse if it is absent."""
    url = env.get(key)
    if not url:
        raise ConfigError(f"{key} is not set in .env; see .env.example")
    guard_test_url(url)
    return url


def require_dev_url(env: Mapping[str, str]) -> str:
    """Return `DEV_DATABASE_URL` from `.env`, guarded by the local guard; refuse if it is absent."""
    url = env.get(DEV_URL_KEY)
    if not url:
        raise ConfigError(f"{DEV_URL_KEY} is not set in .env; see .env.example")
    guard_local_url(url)
    return url


def require_ui_url(env: Mapping[str, str]) -> str:
    """Return `UI_DATABASE_URL` from `.env`, the interface's own connection, guarded by the local guard; refuse if it
    is absent. In the documented setup it uses the same database user as `DEV_DATABASE_URL`: no read-only role exists
    yet (`SECURITY.md`, known limitations)."""
    url = env.get(UI_URL_KEY)
    if not url:
        raise ConfigError(f"{UI_URL_KEY} is not set in .env; see .env.example")
    guard_local_url(url)
    return url


def production_url(environ: Mapping[str, str]) -> str:
    """Return `DATABASE_URL` from the process environment `environ`; refuse if it is absent.

    Never read from `.env`: the owner sets it in the owner's own shell for the production steps.
    """
    url = environ.get(PRODUCTION_URL_KEY)
    if not url:
        raise ConfigError(f"{PRODUCTION_URL_KEY} is not set in the process environment; set it in your own shell")
    return url


def alembic_url(target: str | None, env: Mapping[str, str], environ: Mapping[str, str]) -> str:
    """The URL Alembic connects to: by default the guarded test URL; for target 'dev' the guarded
    development URL; for target 'production' production.

    `env` is the content of `.env`; `environ` the process environment. Production is read from
    `environ` only, never from `env`.
    """
    if target is None:
        return require_test_url(env, TEST_URL_KEY)
    if target == DEV_TARGET:
        return require_dev_url(env)
    if target == PRODUCTION_TARGET:
        return production_url(environ)
    raise ConfigError(f"unknown target '{target}'; the targets are '{DEV_TARGET}' and '{PRODUCTION_TARGET}'")

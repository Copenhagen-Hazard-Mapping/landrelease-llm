# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Where connection URLs come from, and the guard in front of every test connection.

The test URLs come from `.env` and name the owner's local test container only; the guard refuses
anything but a loopback host, port 5433 and a database whose name ends in `_test`. The production
URL comes only from the process environment, set by the owner for the production steps.

This module opens no connection and never writes to the process environment. Error messages name
the offending value but never the password.
"""

from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from psycopg.conninfo import conninfo_to_dict

TEST_URL_KEY = "TEST_DATABASE_URL"
TEST_ADMIN_URL_KEY = "TEST_ADMIN_DATABASE_URL"
PRODUCTION_URL_KEY = "DATABASE_URL"
PRODUCTION_TARGET = "production"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
TEST_PORT = "5433"
TEST_DATABASE_SUFFIX = "_test"
# libpq parameters that would reach a server other than the one `host` names.
REFUSED_PARAMETERS = ("hostaddr", "service")


class GuardError(ValueError):
    """A URL that does not name the local test container."""


class ConfigError(ValueError):
    """A connection setting that is missing or in the wrong place."""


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


def guard_test_url(url: str) -> None:
    """Refuse a URL that is not the local test container: loopback host, port 5433, `*_test`.

    The URL is parsed by libpq, so a host given in the query string or a host list is judged as
    libpq would connect. Host, port and database must each be explicit: an omitted one would be
    filled from `PGHOST`, `PGPORT` or `PGDATABASE`.
    """
    params = conninfo_to_dict(url)
    _check_host(params)
    _check_port(params)
    _check_database(params)


def guard_connection(host: str | None, port: int | str | None, dbname: str | None) -> None:
    """Refuse an open connection that is not the local test container, judged by what it is
    connected to (libpq's `ConnectionInfo`), not by the URL it was opened with.
    """
    given = {"host": host, "port": port, "dbname": dbname}
    params = {key: str(value) for key, value in given.items() if value is not None}
    _check_host(params)
    _check_port(params)
    _check_database(params)


def read_env_file(path: Path = ENV_FILE) -> dict[str, str]:
    """Return the keys of `.env` that have a value; an absent file gives an empty mapping.

    Refuses a file holding `DATABASE_URL`: the production URL belongs in the owner's shell only.
    """
    values = dotenv_values(path)
    if PRODUCTION_URL_KEY in values:
        raise ConfigError(f"{path} holds {PRODUCTION_URL_KEY}; remove it — it is set only in the owner's shell")
    return {key: value for key, value in values.items() if value is not None}


def require_test_url(env: Mapping[str, str], key: str) -> str:
    """Return the test URL under `key`, guarded; refuse if it is absent."""
    url = env.get(key)
    if not url:
        raise ConfigError(f"{key} is not set in .env; see .env.example")
    guard_test_url(url)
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
    """The URL Alembic connects to: the guarded test URL, or production for target 'production'.

    `env` is the content of `.env`; `environ` the process environment. Production is read from
    `environ` only, never from `env`.
    """
    if target is None:
        return require_test_url(env, TEST_URL_KEY)
    if target != PRODUCTION_TARGET:
        raise ConfigError(f"unknown target '{target}'; the only one is '{PRODUCTION_TARGET}'")
    return production_url(environ)

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The test database: created in the owner's local test container for the session, then dropped.

The admin connection issues only CREATE DATABASE and DROP DATABASE IF EXISTS … WITH (FORCE).
Nothing here starts, stops or rebuilds the container; if it cannot be reached, the session fails.
"""

import logging
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from alembic.config import Config
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from landrelease_llm.database import TEST_ADMIN_URL_KEY, TEST_URL_KEY, read_env_file, require_test_url

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
UNREACHABLE = (
    "cannot reach the local test container landrelease-llm-testdb on 127.0.0.1:5433 — "
    "stop and ask the owner to start it"
)


def _drop(admin: psycopg.Connection, name: str) -> None:
    notices: list[str] = []

    def collect(diag: psycopg.errors.Diagnostic) -> None:
        notices.append(diag.message_primary or "")

    admin.add_notice_handler(collect)
    try:
        admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
    finally:
        admin.remove_notice_handler(collect)
    if not notices:
        logger.info("dropped database %s", name)


def _recreate(admin: psycopg.Connection, name: str) -> None:
    _drop(admin, name)
    admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


@pytest.fixture(scope="session")
def admin_connection() -> Iterator[psycopg.Connection]:
    """The connection to `landrelease_llm_admin_test`, from which the test database is managed."""
    admin_url = require_test_url(read_env_file(), TEST_ADMIN_URL_KEY)
    try:
        admin = psycopg.connect(admin_url, autocommit=True, connect_timeout=5)
    except psycopg.OperationalError as exc:
        pytest.fail(f"{UNREACHABLE} ({exc})")
    with admin:
        yield admin


@pytest.fixture(scope="session")
def test_database_url(admin_connection: psycopg.Connection) -> Iterator[str]:
    """Create the test database for the session and yield its URL; drop it afterwards."""
    test_url = require_test_url(read_env_file(), TEST_URL_KEY)
    name = conninfo_to_dict(test_url)["dbname"]
    _recreate(admin_connection, name)
    try:
        yield test_url
    finally:
        _drop(admin_connection, name)


@pytest.fixture
def empty_database_url(admin_connection: psycopg.Connection, test_database_url: str) -> str:
    """The test database, dropped and created again: empty, as `CREATE DATABASE` makes it."""
    _recreate(admin_connection, conninfo_to_dict(test_database_url)["dbname"])
    return test_database_url


@pytest.fixture
def alembic_config() -> Config:
    """Alembic's configuration; `migrations/env.py` connects to `TEST_DATABASE_URL`, guarded."""
    return Config(str(REPO / "alembic.ini"))

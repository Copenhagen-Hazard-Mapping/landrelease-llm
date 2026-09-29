# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The test database: created in the owner's local test container for the session, then dropped.

Creating and dropping go through `landrelease_llm.testdb`, whose admin connection issues only
CREATE DATABASE and DROP DATABASE IF EXISTS … WITH (FORCE). Nothing here starts, stops or rebuilds
the container; if it cannot be reached, the session fails.
"""

from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from alembic.config import Config

from landrelease_llm.database import TEST_URL_KEY, read_env_file, require_test_url
from landrelease_llm.testdb import admin_connection as open_admin_connection
from landrelease_llm.testdb import drop_database, name_of_test_database, recreate_database

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def admin_connection() -> Iterator[psycopg.Connection]:
    """The connection to `landrelease_llm_admin_test`, from which the test database is managed."""
    try:
        with open_admin_connection(read_env_file()) as admin:
            yield admin
    except ConnectionError as exc:
        pytest.fail(str(exc))


@pytest.fixture(scope="session")
def test_database_url(admin_connection: psycopg.Connection) -> Iterator[str]:
    """Create the test database for the session and yield its URL; drop it afterwards."""
    env = read_env_file()
    name = name_of_test_database(env)
    recreate_database(admin_connection, name)
    try:
        yield require_test_url(env, TEST_URL_KEY)
    finally:
        drop_database(admin_connection, name)


@pytest.fixture
def empty_database_url(admin_connection: psycopg.Connection, test_database_url: str) -> str:
    """The test database, dropped and created again: empty, as `CREATE DATABASE` makes it."""
    recreate_database(admin_connection, name_of_test_database(read_env_file()))
    return test_database_url


@pytest.fixture
def alembic_config() -> Config:
    """Alembic's configuration; `migrations/env.py` connects to `TEST_DATABASE_URL`, guarded."""
    return Config(str(REPO / "alembic.ini"))

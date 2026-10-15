# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The test database: created in the owner's local test container for the session, then dropped. And, for every
test, the `.env` the chat-model settings read pointed at an absent file, so no test reads the developer's `.env`.

Creating and dropping go through `landrelease_llm.testdb`, whose admin connection issues only
CREATE DATABASE and DROP DATABASE IF EXISTS … WITH (FORCE). Nothing here starts, stops or rebuilds
the container; if it cannot be reached, the session fails.

Matplotlib's cache goes to a temporary directory (`MPLCONFIGDIR`, P5b B2), set before any test module imports it.
"""

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from alembic.config import Config

from landrelease_llm.answer import llm
from landrelease_llm.database import TEST_URL_KEY, read_env_file, require_test_url
from landrelease_llm.testdb import admin_connection as open_admin_connection
from landrelease_llm.testdb import drop_database, name_of_test_database, recreate_database

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mplconfig-"))


@pytest.fixture(scope="session")
def _absent_env_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("no-env") / ".env"


@pytest.fixture(autouse=True)
def _no_developer_env_for_the_model(monkeypatch: pytest.MonkeyPatch, _absent_env_file: Path) -> None:
    """`LLM_MODEL` and `LLM_BASE_URL` may come from `.env` (owner, 2026-10-12): never the developer's in a test."""
    monkeypatch.setattr(llm, "ENV_FILE", _absent_env_file)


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

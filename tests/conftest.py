# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Test isolation, and the test database: created in the owner's local test container for the session, then dropped.

Isolation (M-17, rules in `isolation.py`), for the whole session:
- no test opens a socket off this machine, and a test not marked `db` none at all, loopback included; DNS only for
  loopback names and IP literals;
- the Mistral key, every proxy variable, `PGHOST`, `PGHOSTADDR`, `PGSERVICE`, `PGSERVICEFILE` and `DATABASE_URL`
  are removed (`DATABASE_URL` is read first, for one comparison);
- no test reads the developer's `.env`. Tests not marked `db` see an absent file, both as `database.ENV_FILE` and
  as the chat-model settings' `llm.ENV_FILE`. Tests marked `db`, and Alembic's `migrations/env.py` under them, see a
  private copy (mode 0600, system temp directory, deleted at the end) holding only `TEST_DATABASE_URL` and
  `TEST_ADMIN_DATABASE_URL`, made only when both pass the test guard and neither names `DATABASE_URL`'s database.

Creating and dropping go through `landrelease_llm.testdb`, whose admin connection issues only
CREATE DATABASE and DROP DATABASE IF EXISTS … WITH (FORCE). Nothing here starts, stops or rebuilds
the container; if it cannot be reached, the session fails.

The private rules (M-12, M-13) are the synthetic files of `tests/private_rules/`, copied when this file is imported,
before any test module (some read the rules at import), to a temporary directory outside the repository, which
`PRIVATE_RULES_DIR` names. A value in the developer's shell is replaced, so no test reads the owner's private rules.

Matplotlib's cache goes to a temporary directory (`MPLCONFIGDIR`, P5b B2), set before any test module imports it.
"""

import os
import shutil
import socket
import tempfile
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from alembic.config import Config
from isolation import (
    LOOKUPS,
    Guard,
    IsolationError,
    guarded_connect,
    guarded_lookup,
    production_database,
    removed_variables,
    select_test_database_values,
    write_private_env,
)

from landrelease_llm import database, private_rules
from landrelease_llm.answer import llm
from landrelease_llm.database import TEST_URL_KEY, read_env_file, require_test_url
from landrelease_llm.testdb import admin_connection as open_admin_connection
from landrelease_llm.testdb import drop_database, name_of_test_database, recreate_database

pytest_plugins = ["pytester"]

REPO = Path(__file__).resolve().parents[1]
#: The developer's `.env`, as the package names it before any patch; read once, only to make the private copy.
DEVELOPER_ENV_FILE = database.ENV_FILE
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mplconfig-"))


#: The guard the patched socket functions consult. Module state, because `pytest_runtest_setup` sets it for each test
#: before any of that test's fixtures, session-scoped ones included, can open a connection.
GUARD = Guard()
#: The synthetic private rules, copied for the run before any test module is imported (M-12, M-13).
SYNTHETIC_RULES = Path(__file__).resolve().parent / "private_rules"
os.environ[private_rules.PRIVATE_RULES_KEY] = shutil.copytree(
    SYNTHETIC_RULES, Path(tempfile.mkdtemp(prefix="private-rules-")) / "rules"
).as_posix()


def _is_db(item: pytest.Item) -> bool:
    return item.get_closest_marker("db") is not None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Loopback for a `db` test only, from before its first fixture until the next test's setup."""
    GUARD.loopback_allowed = _is_db(item)


@pytest.fixture(scope="session", autouse=True)
def isolation(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Guard]:
    """The session's socket guard, environment and absent `.env` files; yields the guard."""
    try:
        GUARD.production = production_database(os.environ)
    except IsolationError as error:
        GUARD.production_error = str(error)
    absent = tmp_path_factory.mktemp("no-env")
    with pytest.MonkeyPatch.context() as patch:
        for name in removed_variables(os.environ):
            patch.delenv(name)
        patch.setattr(database, "ENV_FILE", absent / "database" / ".env")
        patch.setattr(llm, "ENV_FILE", absent / "llm" / ".env")
        for method in ("connect", "connect_ex"):
            patch.setattr(socket.socket, method, guarded_connect(getattr(socket.socket, method), GUARD))
        for lookup in LOOKUPS:
            patch.setattr(socket, lookup, guarded_lookup(getattr(socket, lookup), GUARD))
        yield GUARD


@pytest.fixture(autouse=True)
def _per_test(request: pytest.FixtureRequest, isolation: Guard, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The private `.env` copy for a `db` test; afterwards, fail a test whose refusal was swallowed (caught by a
    broad handler, or raised in a thread)."""
    if _is_db(request.node):
        monkeypatch.setattr(database, "ENV_FILE", request.getfixturevalue("_test_database_env"))
    yield
    if isolation.refused:
        targets = ", ".join(isolation.refused)
        isolation.refused.clear()
        pytest.fail(f"a test reached for the network: {targets}")


@pytest.fixture(scope="session")
def _test_database_env(isolation: Guard) -> Iterator[Path]:
    """The private copy of the two test-database keys; made for the first `db` test, deleted at the end."""
    if isolation.production_error:
        pytest.fail(isolation.production_error)
    try:
        path = write_private_env(select_test_database_values(read_env_file(DEVELOPER_ENV_FILE), isolation.production))
    except IsolationError as error:
        pytest.fail(str(error))
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


@pytest.fixture(scope="session")
def _test_env(_test_database_env: Path) -> dict[str, str]:
    return read_env_file(_test_database_env)


@pytest.fixture(scope="session")
def admin_connection(_test_env: dict[str, str]) -> Iterator[psycopg.Connection]:
    """The connection to `landrelease_llm_admin_test`, from which the test database is managed."""
    try:
        with open_admin_connection(_test_env) as admin:
            yield admin
    except ConnectionError as exc:
        pytest.fail(str(exc))


@pytest.fixture(scope="session")
def test_database_url(admin_connection: psycopg.Connection, _test_env: dict[str, str]) -> Iterator[str]:
    """Create the test database for the session and yield its URL; drop it afterwards."""
    name = name_of_test_database(_test_env)
    recreate_database(admin_connection, name)
    try:
        yield require_test_url(_test_env, TEST_URL_KEY)
    finally:
        drop_database(admin_connection, name)


@pytest.fixture
def empty_database_url(admin_connection: psycopg.Connection, test_database_url: str, _test_env: dict[str, str]) -> str:
    """The test database, dropped and created again: empty, as `CREATE DATABASE` makes it."""
    recreate_database(admin_connection, name_of_test_database(_test_env))
    return test_database_url


@pytest.fixture
def alembic_config() -> Config:
    """Alembic's configuration; `migrations/env.py` connects to `TEST_DATABASE_URL`, guarded, read from the
    private copy that `database.ENV_FILE` names in a `db` test."""
    return Config(str(REPO / "alembic.ini"))

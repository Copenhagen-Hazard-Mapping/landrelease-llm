# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The test database: created in the owner's local test container for the session, then dropped.

The admin connection issues only CREATE DATABASE and DROP DATABASE IF EXISTS … WITH (FORCE).
Nothing here starts, stops or rebuilds the container; if it cannot be reached, the session fails.
"""

import logging
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from landrelease_llm.database import TEST_ADMIN_URL_KEY, TEST_URL_KEY, read_env_file, require_test_url

logger = logging.getLogger(__name__)

UNREACHABLE = (
    "cannot reach the local test container landrelease-llm-testdb on 127.0.0.1:5433 — "
    "stop and ask the owner to start it"
)


def _drop(admin: psycopg.Connection, name: str) -> None:
    notices: list[str] = []
    admin.add_notice_handler(lambda diag: notices.append(diag.message_primary or ""))
    admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
    if not notices:
        logger.info("dropped database %s", name)


@pytest.fixture(scope="session")
def test_database_url() -> Iterator[str]:
    """Create the test database for the session and yield its URL; drop it afterwards."""
    env = read_env_file()
    admin_url = require_test_url(env, TEST_ADMIN_URL_KEY)
    test_url = require_test_url(env, TEST_URL_KEY)
    name = conninfo_to_dict(test_url)["dbname"]
    try:
        admin = psycopg.connect(admin_url, autocommit=True, connect_timeout=5)
    except psycopg.OperationalError as exc:
        pytest.fail(f"{UNREACHABLE} ({exc})")
    with admin:
        _drop(admin, name)
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            yield test_url
        finally:
            _drop(admin, name)

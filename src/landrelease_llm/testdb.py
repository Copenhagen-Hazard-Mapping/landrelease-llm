# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Creating and dropping the test database in the owner's local test container.

Used by the test setup and by the owner's production baseline check, kept outside the repository. The admin
connection, to `landrelease_llm_admin_test`, receives only CREATE DATABASE and DROP DATABASE IF EXISTS … WITH
(FORCE). Both URLs are guarded before a connection is opened. Nothing here starts, stops or rebuilds the container.
"""

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from landrelease_llm.database import TEST_ADMIN_URL_KEY, TEST_URL_KEY, guard_hostaddr, require_test_url

logger = logging.getLogger(__name__)

UNREACHABLE = (
    "cannot reach the local test container landrelease-llm-testdb on 127.0.0.1:5433 — "
    "stop and ask the owner to start it"
)


def drop_database(admin: psycopg.Connection, name: str) -> None:
    """Drop `name` if it exists, closing its sessions; log when something was dropped."""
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


def recreate_database(admin: psycopg.Connection, name: str) -> None:
    """Drop `name` if it exists and create it empty, as CREATE DATABASE makes it."""
    drop_database(admin, name)
    admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


def name_of_test_database(env: Mapping[str, str]) -> str:
    """The name of the test database, from its guarded URL in `.env`."""
    return conninfo_to_dict(require_test_url(env, TEST_URL_KEY))["dbname"]


@contextmanager
def admin_connection(env: Mapping[str, str]) -> Iterator[psycopg.Connection]:
    """An autocommit connection to the admin database, from its guarded URL in `.env`.

    Raises `ConnectionError` naming the container when it cannot be reached, and `GuardError` when the connection
    reached an address that is not loopback (`conn.info.hostaddr`, M-07).
    """
    url = require_test_url(env, TEST_ADMIN_URL_KEY)
    try:
        admin = psycopg.connect(url, autocommit=True, connect_timeout=5)
    except psycopg.OperationalError as exc:
        raise ConnectionError(f"{UNREACHABLE} ({exc})") from exc
    with admin:
        guard_hostaddr(admin.info.hostaddr)
        yield admin

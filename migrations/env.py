# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Alembic environment: which database, and where the version table lives.

By default the guarded `TEST_DATABASE_URL` from `.env`; with `-x target=dev` the guarded
`DEV_DATABASE_URL` from `.env`; with `-x target=production`, which only the owner passes,
`DATABASE_URL` from the process environment. The URL is handed to psycopg exactly as
the guard judged it, never re-parsed. The version table is `rag.alembic_version`; schema `rag` is
created first if absent (it exists on production). Offline (SQL script) mode is not supported.
"""

import logging
import os

import psycopg
from alembic import context
from sqlalchemy import create_engine, pool, text

from landrelease_llm.database import alembic_url, read_env_file

logger = logging.getLogger("alembic.env")
# F2: `alembic.ini` has no logging sections, so without a handler Alembic's INFO lines ("Running upgrade …") are never
# shown. As Alembic's own default configuration: one handler, the root at WARNING, `alembic` at INFO. A handler already
# configured (a test run, a caller) is left as it is.
if not logging.root.handlers:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)-5.5s [%(name)s] %(message)s")
    logging.getLogger("alembic").setLevel(logging.INFO)

VERSION_TABLE_SCHEMA = "rag"


def run_migrations_online() -> None:
    target = context.get_x_argument(as_dictionary=True).get("target")
    url = alembic_url(target, read_env_file(), os.environ)
    logger.info("target: %s", target or "test database")
    engine = create_engine("postgresql+psycopg://", creator=lambda: psycopg.connect(url), poolclass=pool.NullPool)
    with engine.connect() as connection:
        connection.execute(text(f"CREATE SCHEMA IF NOT EXISTS {VERSION_TABLE_SCHEMA}"))
        connection.commit()
        context.configure(connection=connection, version_table_schema=VERSION_TABLE_SCHEMA)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    raise RuntimeError("offline mode is not supported; run against a database")
run_migrations_online()

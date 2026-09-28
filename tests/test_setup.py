# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The session's test database exists in the local test container."""

import psycopg
import pytest

pytestmark = pytest.mark.db


def test_session_database_exists_and_is_landrelease_llm_test(test_database_url: str) -> None:
    with psycopg.connect(test_database_url, connect_timeout=5) as conn:
        (name,) = conn.execute("SELECT current_database()").fetchone()
    assert name == "landrelease_llm_test"

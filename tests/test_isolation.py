# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The test isolation of `conftest.py` and `isolation.py` (M-17), proved without any real service.

Synthetic sockets only: a refused connection is stopped before the system call, an allowed one goes to TCP port 9
on loopback, where nothing listens. The end-to-end proofs run a small suite in a child pytest with a copy of the
real `conftest.py`, so that a test which fails there does not fail this one. No database, no real `.env`.
"""

import os
import shutil
import socket
import stat
import tempfile
from pathlib import Path

import pytest
from isolation import (
    REMOVED_VARIABLES,
    TEST_DATABASE_KEYS,
    Guard,
    IsolationError,
    connection_allowed,
    needs_no_dns,
    production_database,
    removed_variables,
    select_test_database_values,
    write_private_env,
)

from landrelease_llm import database

TESTS = Path(__file__).resolve().parent
TEST_URL = "postgresql://u@127.0.0.1:5433/landrelease_llm_test"
ADMIN_URL = "postgresql://u@127.0.0.1:5433/landrelease_llm_admin_test"
CLOSED_LOOPBACK = ("127.0.0.1", 9)


# The guard inside this session: this test is not marked `db`


def test_a_test_not_marked_db_may_not_connect_even_to_loopback(isolation: Guard) -> None:
    with socket.socket() as sock, pytest.raises(pytest.fail.Exception, match="127.0.0.1"):
        sock.connect(CLOSED_LOOPBACK)
    with socket.socket() as sock, pytest.raises(pytest.fail.Exception):
        sock.connect_ex(CLOSED_LOOPBACK)
    assert isolation.refused == [str(CLOSED_LOOPBACK)] * 2
    isolation.refused.clear()  # proved here; left in place it would fail this test afterwards, as it should


def test_a_dns_lookup_of_a_name_is_refused_and_an_ip_literal_needs_none(isolation: Guard) -> None:
    with pytest.raises(pytest.fail.Exception, match="example.invalid"):
        socket.getaddrinfo("example.invalid", 443)
    assert socket.getaddrinfo("127.0.0.1", 9, type=socket.SOCK_STREAM)
    assert isolation.refused == ["example.invalid"]
    isolation.refused.clear()


def test_an_af_unix_socket_is_not_refused(isolation: Guard) -> None:
    with socket.socket(socket.AF_UNIX) as sock, pytest.raises(OSError):
        sock.connect(str(Path(tempfile.gettempdir()) / "landrelease-llm-absent.sock"))
    assert isolation.refused == []


def test_the_session_removed_the_key_the_proxies_libpq_and_the_production_url() -> None:
    assert removed_variables(os.environ) == []


def test_tests_not_marked_db_read_no_env_file() -> None:
    assert database.ENV_FILE != TESTS.parent / ".env"
    assert not database.ENV_FILE.exists()
    assert database.read_env_file() == {}


# The rules themselves


@pytest.mark.parametrize(
    ("family", "address", "loopback_allowed", "allowed"),
    [
        (socket.AF_INET, ("127.0.0.1", 5433), False, False),
        (socket.AF_INET, ("127.0.0.1", 5433), True, True),
        (socket.AF_INET, ("localhost", 5433), True, True),
        (socket.AF_INET6, ("::1", 5433, 0, 0), True, True),
        (socket.AF_INET, ("192.0.2.1", 5433), True, False),
        (socket.AF_INET, ("db.example.org", 5433), True, False),
        (socket.AF_UNIX, "/tmp/x.sock", False, True),
    ],
)
def test_which_connections_are_allowed(family: int, address: object, loopback_allowed: bool, allowed: bool) -> None:
    assert connection_allowed(family, address, loopback_allowed) is allowed


@pytest.mark.parametrize(
    ("host", "exempt"),
    [(None, True), ("", True), ("localhost", True), (b"127.0.0.1", True), ("::1", True), ("api.example.org", False)],
)
def test_which_lookups_need_no_dns(host: str | bytes | None, exempt: bool) -> None:
    assert needs_no_dns(host) is exempt


def test_the_removed_variables_are_named_including_every_proxy_in_any_case() -> None:
    environ = dict.fromkeys([*REMOVED_VARIABLES, "HTTP_PROXY", "https_proxy", "All_Proxy", "HOME", "PGPORT"], "x")
    assert sorted(removed_variables(environ)) == sorted([*REMOVED_VARIABLES, "HTTP_PROXY", "https_proxy", "All_Proxy"])


def test_db_tests_get_only_the_two_test_database_keys() -> None:
    env = {
        "TEST_DATABASE_URL": TEST_URL,
        "TEST_ADMIN_DATABASE_URL": ADMIN_URL,
        "DEV_DATABASE_URL": "postgresql://u@127.0.0.1:5433/landrelease_llm_dev",
        "OTHER_SETTING": "not-a-test-database-key",
    }
    assert select_test_database_values(env, None) == {
        "TEST_DATABASE_URL": TEST_URL,
        "TEST_ADMIN_DATABASE_URL": ADMIN_URL,
    }
    assert TEST_DATABASE_KEYS == ("TEST_DATABASE_URL", "TEST_ADMIN_DATABASE_URL")


@pytest.mark.parametrize(
    ("admin_url", "named"),
    [
        ("postgresql://u@db.example.org:5433/x_admin_test", "TEST_ADMIN_DATABASE_URL"),
        (None, "TEST_ADMIN_DATABASE_URL"),
        ("postgresql://u@127.0.0.1:5433/landrelease", "'landrelease'"),
    ],
)
def test_db_tests_are_refused_unless_both_urls_pass_the_test_guard(admin_url: str | None, named: str) -> None:
    env = {"TEST_DATABASE_URL": TEST_URL} | ({"TEST_ADMIN_DATABASE_URL": admin_url} if admin_url else {})
    with pytest.raises(IsolationError, match=named):
        select_test_database_values(env, None)


def test_db_tests_are_refused_when_a_test_url_names_the_production_database() -> None:
    env = {"TEST_DATABASE_URL": TEST_URL, "TEST_ADMIN_DATABASE_URL": ADMIN_URL}
    with pytest.raises(IsolationError, match="TEST_DATABASE_URL names the database DATABASE_URL names"):
        select_test_database_values(env, "landrelease_llm_test")
    assert select_test_database_values(env, "landrelease") == env


def test_the_production_database_is_read_by_name_only_and_never_echoed() -> None:
    assert production_database({}) is None
    assert production_database({"DATABASE_URL": "postgresql://u:fake-pw@db.example.org:5432/prod"}) == "prod"
    with pytest.raises(IsolationError) as excinfo:
        production_database({"DATABASE_URL": "postgresql://u:fake%zzpw@db.example.org:5432/prod"})
    assert "fake" not in str(excinfo.value)
    assert "db.example.org" not in str(excinfo.value)


def test_an_unparseable_test_url_is_refused_without_its_text() -> None:
    env = {"TEST_DATABASE_URL": "postgresql://u:fake%zzpw@127.0.0.1:5433/x_test", "TEST_ADMIN_DATABASE_URL": ADMIN_URL}
    with pytest.raises(IsolationError) as excinfo:
        select_test_database_values(env, None)
    assert str(excinfo.value) == "db tests refused: TEST_DATABASE_URL: test URL cannot be parsed"
    assert "fake" not in str(excinfo.value)


def test_the_private_copy_is_mode_0600_outside_pytest_s_temp_and_reads_back() -> None:
    values = {"TEST_DATABASE_URL": TEST_URL, "TEST_ADMIN_DATABASE_URL": ADMIN_URL}
    path = write_private_env(values)
    try:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert path.parent == Path(tempfile.gettempdir())
        assert database.read_env_file(path) == values
    finally:
        path.unlink()


def test_a_value_the_private_copy_could_not_hold_is_refused() -> None:
    with pytest.raises(IsolationError, match="quote or a line break"):
        write_private_env({"TEST_DATABASE_URL": "postgresql://u:it's@127.0.0.1:5433/x_test"})


# End to end, in a child pytest with the real conftest

CHILD_SUITE = '''
import socket
from pathlib import Path

import pytest

from landrelease_llm import database


@pytest.fixture(scope="session")
def _test_database_env(tmp_path_factory):
    """Synthetic: the child's db tests need no real `.env` and no database."""
    path = tmp_path_factory.mktemp("env") / ".env"
    path.write_text("TEST_DATABASE_URL='postgresql://u@127.0.0.1:5433/child_test'\\n")
    return path


def test_a_swallowed_refusal_still_fails():
    try:
        socket.socket().connect(("127.0.0.1", 9))
    except BaseException:
        pass


@pytest.mark.db
def test_a_db_test_may_reach_loopback():
    with socket.socket() as sock, pytest.raises(OSError):  # nothing listens; or the sandbox refuses loopback
        sock.connect(("127.0.0.1", 9))


@pytest.mark.db
def test_a_db_test_may_not_reach_another_machine():
    with socket.socket() as sock:
        sock.connect(("192.0.2.1", 9))  # TEST-NET-1: refused before any packet is sent


@pytest.mark.db
def test_a_db_test_reads_the_private_copy():
    assert database.read_env_file() == {"TEST_DATABASE_URL": "postgresql://u@127.0.0.1:5433/child_test"}
'''


def test_in_a_child_suite_a_swallowed_refusal_fails_and_a_db_test_reaches_loopback_only(
    pytester: pytest.Pytester,
) -> None:
    pytester.makeconftest((TESTS / "conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile(isolation=(TESTS / "isolation.py").read_text(encoding="utf-8"))
    shutil.copytree(TESTS / "private_rules", pytester.path / "private_rules")  # the real conftest copies them (M-12)
    pytester.makepyfile(test_child=CHILD_SUITE)
    pytester.makeini("[pytest]\nmarkers =\n    db: synthetic db tests\n")

    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "-q")

    # The swallowed refusal passes its call and errors at teardown; the refused db test fails, and its refusal is
    # reported again at teardown.
    outcomes = result.parseoutcomes()
    assert (outcomes.get("passed"), outcomes.get("failed"), outcomes.get("errors")) == (3, 1, 2), result.stdout.str()
    result.stdout.fnmatch_lines(
        [
            "*ERROR at teardown of test_a_swallowed_refusal_still_fails*",
            "*Failed: a test opened a connection to ('192.0.2.1', 9)*",
            "*FAILED*test_a_db_test_may_not_reach_another_machine*",
        ],
        consecutive=False,
    )

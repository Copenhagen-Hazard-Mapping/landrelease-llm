# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The guard in front of every test connection, and where connection URLs come from.

No database: nothing here opens a connection.
"""

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from landrelease_llm import database
from landrelease_llm.database import ConfigError, GuardError


def test_database_not_ending_in_test_is_refused_naming_it() -> None:
    with pytest.raises(GuardError) as excinfo:
        database.guard_test_url("postgresql://u:secret-pw@localhost:5433/landrelease")
    assert "'landrelease'" in str(excinfo.value)
    assert "secret-pw" not in str(excinfo.value)


@pytest.mark.parametrize(
    ("url", "named"),
    [
        ("postgresql://u@db.example.org:5433/x_test", "'db.example.org'"),
        ("postgresql://u@localhost:5433/x_test?host=db.example.org", "'db.example.org'"),
        ("postgresql://u@localhost:5433,db.example.org:5433/x_test", "'localhost,db.example.org'"),
        ("postgresql://u@localhost:5433/x_test?hostaddr=198.51.100.1", "'hostaddr'"),
        ("postgresql://u@localhost:5433/x_test?service=prod", "'service'"),
    ],
)
def test_non_loopback_host_is_refused_naming_it(url: str, named: str) -> None:
    with pytest.raises(GuardError) as excinfo:
        database.guard_test_url(url)
    assert named in str(excinfo.value)


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://u@localhost:5433/x_test",
        "postgresql://u@127.0.0.1:5433/x_test",
        "postgresql://u@[::1]:5433/x_test",
    ],
)
def test_loopback_host_on_5433_with_test_database_passes(url: str) -> None:
    assert database.guard_test_url(url) is None


def test_port_5432_is_refused_naming_it() -> None:
    with pytest.raises(GuardError) as excinfo:
        database.guard_test_url("postgresql://u@localhost:5432/x_test")
    assert "'5432'" in str(excinfo.value)


def test_other_port_is_refused_naming_it() -> None:
    with pytest.raises(GuardError) as excinfo:
        database.guard_test_url("postgresql://u@localhost:5434/x_test")
    assert "'5434'" in str(excinfo.value)


@pytest.mark.parametrize(
    ("url", "named"),
    [
        ("postgresql://u@%2Ftmp:5433/x_test", "'/tmp'"),
        ("postgresql:///x_test?port=5433", "no host"),
        ("postgresql://u@localhost/x_test", "no port"),
        ("postgresql://u@localhost:5433", "no database"),
    ],
)
def test_socket_path_or_omitted_part_is_refused_naming_it(url: str, named: str) -> None:
    with pytest.raises(GuardError) as excinfo:
        database.guard_test_url(url)
    assert named in str(excinfo.value)


def test_env_file_gives_both_test_urls_and_leaves_environment_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    monkeypatch.delenv("TEST_ADMIN_DATABASE_URL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TEST_DATABASE_URL=postgresql://u@127.0.0.1:5433/landrelease_llm_test\n"
        "TEST_ADMIN_DATABASE_URL=postgresql://u@127.0.0.1:5433/landrelease_llm_admin_test\n"
    )
    before = dict(os.environ)

    env = database.read_env_file(env_file)

    assert database.require_test_url(env, "TEST_DATABASE_URL") == "postgresql://u@127.0.0.1:5433/landrelease_llm_test"
    assert database.require_test_url(env, "TEST_ADMIN_DATABASE_URL") == (
        "postgresql://u@127.0.0.1:5433/landrelease_llm_admin_test"
    )
    assert dict(os.environ) == before
    with pytest.raises(ConfigError) as excinfo:
        database.require_test_url(database.read_env_file(tmp_path / "missing.env"), "TEST_DATABASE_URL")
    assert "TEST_DATABASE_URL" in str(excinfo.value)


def test_without_a_path_the_file_database_env_file_names_at_call_time_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test setup points `database.ENV_FILE` elsewhere (M-17); a default bound at import would ignore that.
    `dotenv_values` is recorded, not run, so no real `.env` is ever opened here."""
    seen: list[Path] = []
    monkeypatch.setattr(database, "dotenv_values", lambda path: seen.append(path) or {})
    monkeypatch.setattr(database, "ENV_FILE", tmp_path / ".env")

    database.read_env_file()

    assert seen == [tmp_path / ".env"]


def test_database_url_key_in_env_file_is_refused_naming_it(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TEST_DATABASE_URL=postgresql://u@127.0.0.1:5433/landrelease_llm_test\n"
        "DATABASE_URL=postgresql://u:prod-pw@db.example.org:5432/landrelease\n"
    )
    with pytest.raises(ConfigError) as excinfo:
        database.read_env_file(env_file)
    assert "DATABASE_URL" in str(excinfo.value)
    assert "prod-pw" not in str(excinfo.value)


def test_alembic_url_is_the_guarded_test_url_by_default_and_production_only_from_environment() -> None:
    env = {"TEST_DATABASE_URL": "postgresql://u@localhost:5433/landrelease_llm_test"}
    production = "postgresql://u@db.example.org:5432/landrelease"

    assert database.alembic_url(None, env, {}) == "postgresql://u@localhost:5433/landrelease_llm_test"
    with pytest.raises(GuardError):
        database.alembic_url(None, {"TEST_DATABASE_URL": production}, {})
    assert database.alembic_url("production", env, {"DATABASE_URL": production}) == production
    with pytest.raises(ConfigError) as excinfo:
        database.alembic_url("production", {**env, "DATABASE_URL": production}, {})
    assert "DATABASE_URL" in str(excinfo.value)
    with pytest.raises(ConfigError) as excinfo:
        database.alembic_url("staging", env, {})
    assert "'staging'" in str(excinfo.value)


# The persistent development database (P2, option b): exactly one extra name, loopback and 5433 only.
DEV_URL = "postgresql://u@localhost:5433/landrelease_llm_dev"


@pytest.mark.parametrize(
    "url",
    [
        DEV_URL,
        "postgresql://u@127.0.0.1:5433/landrelease_llm_dev",
        "postgresql://u@[::1]:5433/landrelease_llm_dev",
        "postgresql://u@localhost:5433/x_test",
    ],
)
def test_local_guard_admits_the_development_database_and_test_databases(url: str) -> None:
    assert database.guard_local_url(url) is None


@pytest.mark.parametrize(
    "name",
    ["landrelease", "landrelease_llm_dev2", "landrelease_llm_devel", "xlandrelease_llm_dev", "landrelease_llm_DEV"],
)
def test_local_guard_still_refuses_every_other_name_without_test(name: str) -> None:
    with pytest.raises(GuardError) as excinfo:
        database.guard_local_url(f"postgresql://u@localhost:5433/{name}")
    assert f"'{name}'" in str(excinfo.value)


@pytest.mark.parametrize(
    ("url", "named"),
    [
        ("postgresql://u@db.example.org:5433/landrelease_llm_dev", "'db.example.org'"),
        ("postgresql://u@localhost:5432/landrelease_llm_dev", "'5432'"),
        ("postgresql://u@%2Ftmp:5433/landrelease_llm_dev", "'/tmp'"),
    ],
)
def test_development_database_on_another_host_or_port_is_refused(url: str, named: str) -> None:
    with pytest.raises(GuardError) as excinfo:
        database.guard_local_url(url)
    assert named in str(excinfo.value)


def test_test_setup_refuses_the_development_database() -> None:
    with pytest.raises(GuardError) as excinfo:
        database.guard_test_url(DEV_URL)
    assert "'landrelease_llm_dev'" in str(excinfo.value)
    with pytest.raises(GuardError):
        database.require_test_url({"TEST_DATABASE_URL": DEV_URL}, "TEST_DATABASE_URL")


def test_alembic_dev_target_is_the_guarded_development_url() -> None:
    assert database.alembic_url("dev", {"DEV_DATABASE_URL": DEV_URL}, {}) == DEV_URL
    with pytest.raises(GuardError):
        database.alembic_url("dev", {"DEV_DATABASE_URL": "postgresql://u@localhost:5432/landrelease_llm_dev"}, {})
    with pytest.raises(ConfigError) as excinfo:
        database.alembic_url("dev", {}, {"DEV_DATABASE_URL": DEV_URL})
    assert "DEV_DATABASE_URL" in str(excinfo.value)


def test_a_value_holding_another_key_is_refused_naming_both_keys_and_no_value(tmp_path: Path) -> None:
    """Owner, 2026-10-06: an appended key joined to the previous line (no final newline) must not pass silently."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DEV_DATABASE_URL=postgresql://u:secret-pw@127.0.0.1:5433/landrelease_llm_devPROSE_REPORT_DIR=/out/prose\n"
    )

    with pytest.raises(ConfigError) as excinfo:
        database.read_env_file(env_file)

    message = str(excinfo.value)
    assert "DEV_DATABASE_URL" in message and "PROSE_REPORT_DIR" in message
    assert "secret-pw" not in message and "/out/prose" not in message


def test_lower_case_url_parameters_stay_allowed(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    url = "postgresql://u@127.0.0.1:5433/landrelease_llm_test?sslmode=require&application_name=tests"
    env_file.write_text(f"TEST_DATABASE_URL={url}\n")

    assert database.read_env_file(env_file) == {"TEST_DATABASE_URL": url}


def test_the_interface_url_is_its_own_key_in_env_file_guarded_like_the_development_url() -> None:
    """Q7 (owner, 2026-10-08): `UI_DATABASE_URL`, a third key, guarded like the others; never `DEV_DATABASE_URL`."""
    ui_url = "postgresql://landrelease_llm_ui@127.0.0.1:5433/landrelease_llm_dev"
    assert database.require_ui_url({"UI_DATABASE_URL": ui_url, "DEV_DATABASE_URL": DEV_URL}) == ui_url
    with pytest.raises(ConfigError) as excinfo:
        database.require_ui_url({"DEV_DATABASE_URL": DEV_URL})
    assert "UI_DATABASE_URL" in str(excinfo.value)
    with pytest.raises(GuardError) as excinfo:
        database.require_ui_url({"UI_DATABASE_URL": "postgresql://u@localhost:5432/landrelease"})
    assert "'5432'" in str(excinfo.value)


# libpq's environment (M-07): parameters the URL leaves out are taken from it, so the guard would judge the wrong server

TEST_URL = "postgresql://u@127.0.0.1:5433/landrelease_llm_test"
DEV_URL = "postgresql://u@127.0.0.1:5433/landrelease_llm_dev"


@pytest.mark.parametrize("variable", ["PGHOST", "PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE"])
@pytest.mark.parametrize(
    "check",
    [
        lambda: database.guard_test_url(TEST_URL),
        lambda: database.require_dev_url({"DEV_DATABASE_URL": DEV_URL}),
        lambda: database.require_ui_url({"UI_DATABASE_URL": DEV_URL}),
    ],
    ids=["test", "development", "interface"],
)
def test_a_libpq_variable_that_could_reach_another_server_is_refused_naming_it_not_its_value(
    monkeypatch: pytest.MonkeyPatch, variable: str, check: object
) -> None:
    monkeypatch.setenv(variable, "fake-value-never-shown")
    with pytest.raises(GuardError) as excinfo:
        check()
    assert variable in str(excinfo.value)
    assert "fake-value-never-shown" not in str(excinfo.value)


def test_without_those_variables_the_urls_pass() -> None:
    database.guard_test_url(TEST_URL)
    assert database.require_dev_url({"DEV_DATABASE_URL": DEV_URL}) == DEV_URL


@pytest.mark.parametrize("hostaddr", ["127.0.0.1", "::1"])
def test_a_connection_to_a_loopback_address_passes_the_address_check(hostaddr: str) -> None:
    database.guard_hostaddr(hostaddr)


@pytest.mark.parametrize("hostaddr", ["198.51.100.1", "192.0.2.1", "2001:db8::1", "", "localhost"])
def test_a_connection_to_any_other_address_is_refused_naming_it(hostaddr: str) -> None:
    with pytest.raises(GuardError) as excinfo:
        database.guard_hostaddr(hostaddr)
    assert f"'{hostaddr}'" in str(excinfo.value)


@pytest.mark.parametrize(
    ("check", "missing"),
    [
        (lambda: database.guard_test_url("postgresql://u@:5433/x_test"), "names no host"),
        (lambda: database.guard_test_url("postgresql://u@127.0.0.1/x_test"), "names no port"),
        (lambda: database.guard_test_url("postgresql://u@127.0.0.1:5433/"), "names no database"),
        (
            lambda: database.require_dev_url({"DEV_DATABASE_URL": "postgresql://u@127.0.0.1/landrelease_llm_dev"}),
            "no port",
        ),
        (lambda: database.require_ui_url({"UI_DATABASE_URL": "postgresql://u@127.0.0.1:5433/"}), "no database"),
    ],
)
def test_host_port_and_database_must_be_explicit_so_pgport_and_pgdatabase_cannot_fill_a_gap(
    monkeypatch: pytest.MonkeyPatch, check: object, missing: str
) -> None:
    """libpq fills an omitted part from `PGPORT`, `PGDATABASE` (and `PGHOST`, refused anyway); a guarded URL may omit
    none."""
    monkeypatch.setenv("PGPORT", "9999")
    monkeypatch.setenv("PGDATABASE", "elsewhere_test")
    with pytest.raises(GuardError, match=missing):
        check()


def test_env_file_errors_name_the_file_not_its_directory(tmp_path: Path) -> None:
    """M-18: these messages reach the page (`ui/app.py`, "Not started: …"); the directory would show the home path."""
    env_file = tmp_path / ".env"
    env_file.write_text("DATABASE_URL=postgresql://u@db.example.org:5432/landrelease\n")
    with pytest.raises(ConfigError) as excinfo:
        database.read_env_file(env_file)
    assert str(excinfo.value).startswith(".env holds DATABASE_URL")
    assert str(tmp_path) not in str(excinfo.value)


# M-26: no part of a password in the `.env` check's or the URL guards' messages


def test_a_password_holding_an_upper_case_run_and_equals_sign_is_refused_naming_no_part_of_it(tmp_path: Path) -> None:
    """`QZ9=` inside a password looks like a merged key; a name not documented in `.env.example` is not shown."""
    env_file = tmp_path / ".env"
    env_file.write_text("DEV_DATABASE_URL=postgresql://u:fakeQZ9=pw@127.0.0.1:5433/landrelease_llm_dev\n")

    with pytest.raises(ConfigError) as excinfo:
        database.read_env_file(env_file)

    message = str(excinfo.value)
    assert "DEV_DATABASE_URL" in message
    for part in ("fakeQZ9=pw", "QZ9", "fake", "=pw"):
        assert part not in message


def test_a_merged_line_still_names_both_keys_when_the_password_also_holds_such_a_run(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DEV_DATABASE_URL=postgresql://u:fakeQZ9=pw@127.0.0.1:5433/landrelease_llm_devPROSE_REPORT_DIR=/out/prose\n"
    )

    with pytest.raises(ConfigError) as excinfo:
        database.read_env_file(env_file)

    message = str(excinfo.value)
    assert "DEV_DATABASE_URL" in message and "PROSE_REPORT_DIR" in message
    assert "QZ9" not in message and "fake" not in message and "/out/prose" not in message


@pytest.mark.parametrize(
    ("check", "named"),
    [
        (lambda env: database.require_test_url(env, "TEST_DATABASE_URL"), "test URL cannot be parsed"),
        (lambda env: database.guard_local_url(env["TEST_DATABASE_URL"]), "local URL cannot be parsed"),
    ],
)
def test_a_url_with_a_malformed_percent_escape_is_refused_naming_no_part_of_the_password(
    tmp_path: Path, check: Callable[[dict[str, str]], object], named: str
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_DATABASE_URL=postgresql://u:fa%zzKEpw@127.0.0.1:5433/landrelease_llm_test\n")

    with pytest.raises(GuardError) as excinfo:
        check(database.read_env_file(env_file))

    message = str(excinfo.value)
    assert message == named
    assert excinfo.value.__cause__ is None and excinfo.value.__suppress_context__
    for part in ("fa%zzKEpw", "%zz", "KEpw", "fa"):
        assert part not in message

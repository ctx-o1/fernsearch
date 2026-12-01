from pathlib import Path
from unittest.mock import Mock, call

import pytest

from fern import paths


def test_default_database_uses_one_user_directory_across_working_directories(
    monkeypatch, tmp_path
):
    user_data = tmp_path / "profile" / "fernsearch"
    platform_directory = Mock(return_value=user_data)
    monkeypatch.setattr(paths, "user_data_path", platform_directory)
    first_workdir = tmp_path / "first"
    second_workdir = tmp_path / "second"
    first_workdir.mkdir()
    second_workdir.mkdir()

    monkeypatch.chdir(first_workdir)
    first = paths.default_db_path()
    monkeypatch.chdir(second_workdir)
    second = paths.default_db_path()

    assert first == second == user_data / "chromadb"
    assert platform_directory.call_args_list == [
        call("fernsearch", appauthor=False),
        call("fernsearch", appauthor=False),
    ]
    assert not user_data.exists()


def test_explicit_database_overrides_environment_and_accepts_path_objects(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FERN_DB_PATH", str(tmp_path / "environment"))

    selected = paths.resolve_db_path(Path("explicit") / ".." / "library")

    assert selected == tmp_path / "library"
    assert isinstance(selected, Path)
    assert not selected.exists()


def test_environment_is_read_when_database_is_selected(monkeypatch, tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    monkeypatch.setenv("FERN_DB_PATH", str(first))
    assert paths.resolve_db_path() == first

    monkeypatch.setenv("FERN_DB_PATH", str(second))
    assert paths.resolve_db_path() == second
    assert not first.exists()
    assert not second.exists()


@pytest.mark.parametrize("environment", [None, ""])
def test_missing_or_empty_environment_uses_user_database(
    monkeypatch, tmp_path, environment
):
    user_data = tmp_path / "profile" / "fernsearch"
    monkeypatch.setattr(paths, "user_data_path", lambda *args, **kwargs: user_data)
    if environment is None:
        monkeypatch.delenv("FERN_DB_PATH", raising=False)
    else:
        monkeypatch.setenv("FERN_DB_PATH", environment)

    assert paths.resolve_db_path() == user_data / "chromadb"
    assert not user_data.exists()


@pytest.mark.parametrize("use_environment", [False, True])
def test_home_directory_expands_for_explicit_and_environment_paths(
    monkeypatch, tmp_path, use_environment
):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    if use_environment:
        monkeypatch.setenv("FERN_DB_PATH", "~/library")
        selected = paths.resolve_db_path()
    else:
        selected = paths.resolve_db_path("~/library")

    assert selected == home / "library"
    assert not home.exists()


def test_explicit_empty_path_does_not_fall_back_to_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("FERN_DB_PATH", str(tmp_path / "environment"))

    with pytest.raises(ValueError):
        paths.resolve_db_path("")


@pytest.mark.parametrize("explicit", [False, True])
def test_search_initialization_resolves_database_without_creating_storage(
    monkeypatch, tmp_path, explicit
):
    from fern import embed

    LocalImageSearch = embed.LocalImageSearch

    environment = tmp_path / "environment"
    requested = tmp_path / "explicit"
    monkeypatch.setenv("FERN_DB_PATH", str(environment))
    monkeypatch.setattr(embed.torch.cuda, "is_available", lambda: False)
    initialized = []
    loaded = []
    monkeypatch.setattr(
        LocalImageSearch, "_init_chroma", lambda instance: initialized.append(instance.db_path)
    )
    monkeypatch.setattr(
        LocalImageSearch, "_load_model", lambda instance: loaded.append(instance)
    )

    instance = LocalImageSearch(**({"db_path": requested} if explicit else {}))

    expected = requested if explicit else environment
    assert instance.db_path == str(expected)
    assert initialized == [str(expected)]
    assert loaded == [instance]
    assert not expected.exists()

import sys

import pytest


@pytest.fixture
def isolated_entrypoints(monkeypatch):
    from fern import cli, embed, server

    opened_databases = []
    loaded_models = []
    served = []
    monkeypatch.setattr(embed.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        embed.LocalImageSearch,
        "_init_chroma",
        lambda instance: opened_databases.append(instance.db_path),
    )
    monkeypatch.setattr(
        embed.LocalImageSearch,
        "_load_model",
        lambda instance: loaded_models.append(instance),
    )
    monkeypatch.setattr(
        embed.LocalImageSearch,
        "get_stats",
        lambda instance: {
            "total_images": 0,
            "model_name": instance.model_name,
            "collection_name": "test-library",
            "last_indexed": None,
        },
    )
    monkeypatch.setattr(server, "searcher", None)
    monkeypatch.setattr(
        server.uvicorn, "run", lambda *args, **kwargs: served.append((args, kwargs))
    )
    return cli, embed, server, opened_databases, loaded_models, served


@pytest.mark.parametrize("entrypoint", ["cli", "server", "embed"])
@pytest.mark.parametrize("explicit", [False, True])
def test_entrypoints_choose_current_environment_or_explicit_database(
    monkeypatch, tmp_path, isolated_entrypoints, entrypoint, explicit
):
    cli, embed, server, opened, loaded, served = isolated_entrypoints
    # All entrypoint modules are already imported before this environment changes.
    monkeypatch.chdir(tmp_path)
    environment = tmp_path / "environment-library"
    requested = tmp_path / "requested-library"
    monkeypatch.setenv("FERN_DB_PATH", str(environment))
    options = ["--db-path", "requested-library"] if explicit else []

    if entrypoint == "cli":
        monkeypatch.setattr(sys, "argv", ["fern", *options, "stats"])
        cli.main()
    elif entrypoint == "server":
        monkeypatch.setattr(sys, "argv", ["fern-server", *options])
        server.main()
    else:
        monkeypatch.setattr(sys, "argv", ["fern-embed", *options, "--stats"])
        embed.main()

    assert opened == [str(requested if explicit else environment)]
    assert len(served) == (1 if entrypoint == "server" else 0)
    assert len(loaded) == (0 if entrypoint == "server" else 1)
    assert not environment.exists()
    assert not requested.exists()


@pytest.mark.parametrize("explicit", [False, True])
def test_cli_serve_forwards_absolute_database_before_server_starts(
    monkeypatch, tmp_path, isolated_entrypoints, explicit
):
    cli, _, server, opened, loaded, served = isolated_entrypoints
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FERN_DB_PATH", "environment-library")
    options = ["--db-path", "requested-library"] if explicit else []
    forwarded = []

    def capture_server_arguments():
        forwarded.extend(sys.argv[1:])
        # Resolution must be pinned before handing control to the server.
        monkeypatch.setenv("FERN_DB_PATH", "changed-after-forwarding")

    monkeypatch.setattr(server, "main", capture_server_arguments)
    monkeypatch.setattr(sys, "argv", ["fern", *options, "serve"])

    cli.main()

    expected = tmp_path / ("requested-library" if explicit else "environment-library")
    assert forwarded == ["--db-path", str(expected)]
    assert opened == loaded == served == []
    assert not expected.exists()


def test_cli_rejects_empty_database_before_starting_server(
    monkeypatch, isolated_entrypoints, capsys
):
    cli, _, _, opened, loaded, served = isolated_entrypoints
    monkeypatch.setattr(sys, "argv", ["fern", "--db-path", "", "serve"])

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    assert "Database path must not be empty" in capsys.readouterr().err
    assert opened == loaded == served == []

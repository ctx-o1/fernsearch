import sys

import pytest


@pytest.fixture
def cli_calls(monkeypatch, tmp_path):
    from fern import cli

    calls = []
    root = {"id": "photos", "path": str(tmp_path / "photos"), "count": 3,
            "include_media": True, "last_run": {"status": "completed"}}

    class Engine:
        collection_name = "fixture"

        def __init__(self, **kwargs):
            calls.append(("init", kwargs))

        def list_folders(self):
            return [root]

        def get_folder(self, root_id):
            assert root_id == "photos"
            return root

        def remove_folder(self, root_id):
            calls.append(("remove", root_id))

        def index_images(self, path, **kwargs):
            calls.append(("index", path, kwargs))
            return True

        def clear_database(self):
            pytest.fail("A folder rebuild must never clear the whole library")

        def get_stats(self):
            return {"total_images": 3, "collection_name": "fixture", "model_name": "m", "last_indexed": None}

        def ensure_model(self):
            calls.append(("ensure_model",))

        def search(self, query, top_k, **kwargs):
            calls.append(("search", query, top_k, kwargs))
            return []

        def display_results(self, results):
            pass

    monkeypatch.setattr(cli, "LocalImageSearch", Engine)
    return cli, calls, root


@pytest.mark.parametrize("arguments", [["folders"], ["folders", "list"]])
def test_folder_listing_does_not_load_model(monkeypatch, cli_calls, capsys, arguments):
    cli, calls, _ = cli_calls
    monkeypatch.setattr(sys, "argv", ["fern", *arguments])
    cli.main()
    assert calls[0][1]["defer_model"] is True
    output = capsys.readouterr().out
    assert "photos" in output
    assert "Database:" in output
    assert "Model:" in output


@pytest.mark.parametrize("action,resume", [("refresh", True), ("rebuild", False)])
def test_folder_index_actions_are_scoped(monkeypatch, cli_calls, action, resume):
    cli, calls, root = cli_calls
    monkeypatch.setattr(sys, "argv", ["fern", "folders", action, "photos"])
    cli.main()
    assert calls[0][1]["defer_model"] is False
    assert calls[1] == ("index", root["path"], {"resume": resume, "include_media": True})


def test_folder_removal_does_not_load_model_or_delete_sources(monkeypatch, cli_calls):
    cli, calls, _ = cli_calls
    monkeypatch.setattr(sys, "argv", ["fern", "folders", "remove", "photos"])
    cli.main()
    assert calls[0][1]["defer_model"] is True
    assert calls[1] == ("remove", "photos")


def test_embed_reindex_never_clears_other_folders(monkeypatch, cli_calls):
    cli, calls, root = cli_calls
    monkeypatch.setattr(sys, "argv", ["fern", "embed", root["path"], "--reindex"])
    cli.main()
    assert calls[1][0:2] == ("index", root["path"])
    assert calls[1][2]["resume"] is False


@pytest.mark.parametrize(
    "command", [["embed", "photos"], ["folders", "refresh", "photos"], ["folders", "rebuild", "photos"]]
)
def test_index_commands_announce_model_loading_before_constructor(
    monkeypatch, cli_calls, capsys, command
):
    cli, _, _ = cli_calls
    constructor = cli.LocalImageSearch
    monkeypatch.delenv("FERN_DEBUG", raising=False)

    def load_model(**kwargs):
        assert "Loading model:" in capsys.readouterr().out
        return constructor(**kwargs)

    monkeypatch.setattr(cli, "LocalImageSearch", load_model)
    monkeypatch.setattr(sys, "argv", ["fern", *command])
    cli.main()


def test_stats_does_not_load_model(monkeypatch, cli_calls, capsys):
    cli, calls, _ = cli_calls
    monkeypatch.setattr(sys, "argv", ["fern", "stats"])
    cli.main()
    assert calls == [("init", {"model_name": cli.DEFAULT_MODEL, "db_path": calls[0][1]["db_path"], "defer_model": True})]
    assert "Total images: 3" in capsys.readouterr().out


def test_search_on_empty_index_exits_without_loading_model(monkeypatch, cli_calls):
    cli, calls, _ = cli_calls
    base = cli.LocalImageSearch

    class EmptyEngine(base):
        def get_stats(self):
            return {"total_images": 0, "collection_name": "fixture"}

    monkeypatch.setattr(cli, "LocalImageSearch", EmptyEngine)
    monkeypatch.setattr(sys, "argv", ["fern", "search", "red car"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert calls[0][1]["defer_model"] is True
    assert ("ensure_model",) not in calls


def test_search_passes_root_filter_to_engine(monkeypatch, cli_calls):
    cli, calls, _ = cli_calls
    monkeypatch.setattr(sys, "argv", ["fern", "search", "red car", "--folder", "photos"])
    cli.main()
    assert ("ensure_model",) in calls
    assert calls[-1] == ("search", "red car", 5, {"root_id": "photos"})


@pytest.mark.parametrize(
    "arguments,expected",
    [
        (["serve", "photos"], "photos"),
        (["serve", "--folder", "photos"], "photos"),
        (["serve", "/tmp/my-photos", "--port", "8080"], "/tmp/my-photos"),
    ],
)
def test_serve_forwards_folder_argument_to_server(monkeypatch, arguments, expected):
    from fern import cli
    import fern.server as server

    captured = []

    def fake_web_main():
        captured.append(list(sys.argv))

    monkeypatch.setattr(server, "main", fake_web_main)
    monkeypatch.setattr(sys, "argv", ["fern", *arguments])

    cli.main()

    assert len(captured) == 1
    argv = captured[0]
    assert "--folder" in argv
    assert argv[argv.index("--folder") + 1] == expected


def test_serve_rejects_positional_and_flag_folder_together(monkeypatch, capsys):
    from fern import cli

    monkeypatch.setattr(sys, "argv", ["fern", "serve", "photos", "--folder", "other"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "not both" in capsys.readouterr().err.lower()


def test_cli_handles_keyboard_interrupt_gracefully(monkeypatch, cli_calls, capsys):
    cli, _, _ = cli_calls
    base = cli.LocalImageSearch

    class InterruptedEngine(base):
        def get_stats(self):
            raise KeyboardInterrupt()

    monkeypatch.setattr(cli, "LocalImageSearch", InterruptedEngine)
    monkeypatch.setattr(sys, "argv", ["fern", "stats"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 130
    assert "Interrupted" in capsys.readouterr().err

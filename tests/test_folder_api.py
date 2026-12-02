"""HTTP orchestration tests without embeddings or a persistent collection."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


class StubLibrary:
    def __init__(self, root, busy_error):
        self.model_ready = True
        self.model_error = None
        self.busy_error = busy_error
        self.lease = None
        self.reservations = 0
        self.releases = 0
        self.index_calls = []
        self.removed_roots = []
        self.clears = 0
        self.search_calls = []
        self.image_calls = []
        self.collection_calls = []
        self.fail_worker = False
        self.folders = {
            "root": {
                "id": "root", "path": str(root), "include_media": True,
                "last_run": None, "count": 1, "directories": [],
            }
        }
        self.source = root / "source.jpg"
        self.source.write_bytes(b"source stays on disk")
        self.collection = SimpleNamespace(
            count=lambda: 1, metadata={}, get=self.get_records
        )

    def list_folders(self):
        return list(self.folders.values())

    def get_folder(self, root_id):
        if root_id not in self.folders:
            raise ValueError("Unknown folder")
        return self.folders[root_id]

    def acquire_mutation(self):
        if self.lease is not None:
            raise self.busy_error("Writer already reserved")
        self.lease = object()
        self.reservations += 1
        return self.lease

    def release_mutation(self, lease):
        assert lease is self.lease
        self.lease = None
        self.releases += 1

    def register_folder(self, path, include_media=False, *, _lease=None):
        assert _lease is self.lease and _lease is not None
        if not Path(path).is_dir():
            raise ValueError("Folder does not exist")
        folder = self.folders["root"]
        folder["include_media"] = include_media
        return folder

    def index_images(self, path, *, resume=True, include_media=False, _lease=None):
        assert _lease is self.lease and _lease is not None
        self.index_calls.append((path, resume, include_media))
        if self.fail_worker:
            raise RuntimeError("Worker failed")
        return True

    def remove_folder(self, root_id, *, _lease=None):
        assert _lease is self.lease and _lease is not None
        self.removed_roots.append(root_id)
        del self.folders[root_id]

    def clear_database(self, *, _lease=None):
        assert _lease is self.lease and _lease is not None
        self.clears += 1
        return True

    def get_records(self, **kwargs):
        self.collection_calls.append(kwargs)
        return {
            "ids": [str(self.source)],
            "metadatas": [{
                "path": str(self.source), "root_id": "root", "width": 12, "height": 8,
            }],
        }

    def search_candidates(self, query, top_k, **kwargs):
        self.search_calls.append((query, top_k, kwargs))
        return []

    def search_by_image(self, **kwargs):
        self.image_calls.append(kwargs)
        return []

    def get_stats(self):
        return {"total_images": 1}

    def get_image_version(self, path):
        return "version"


@pytest.fixture
def folder_api(monkeypatch, tmp_path):
    import fern.server

    server = importlib.reload(fern.server)
    library = StubLibrary(tmp_path, server.MutationBusyError)
    library.reranker = server.NoOpReranker()
    pending = []

    class PendingThread:
        def __init__(self, *, target, daemon):
            self.target = target

        def start(self):
            pending.append(self.target)

    # Replace only the server's namespace, leaving TestClient's threads intact.
    monkeypatch.setattr(server, "threading", SimpleNamespace(Thread=PendingThread))
    monkeypatch.setattr(server, "searcher", library)
    with TestClient(server.app) as client:
        yield client, library, pending


@pytest.mark.parametrize("model_error", [None, "Model unavailable"])
def test_folder_list_available_without_ready_model(folder_api, model_error):
    client, library, pending = folder_api
    library.model_ready = False
    library.model_error = model_error

    response = client.get("/folders")

    assert response.status_code == 200
    assert response.json()["folders"][0]["id"] == "root"
    assert library.reservations == 0
    assert pending == []


def test_pending_worker_reserves_writer_before_it_runs(folder_api):
    client, library, pending = folder_api
    response = client.post("/folders", json={"path": library.folders["root"]["path"]})
    assert response.status_code == 200
    assert len(pending) == 1
    assert library.lease is not None
    assert library.index_calls == []

    for method, endpoint, body in [
        ("post", "/folders/root/refresh", {}),
        ("post", "/folders/root/reindex", {}),
        ("delete", "/folders/root", None),
        ("post", "/clear", {}),
        ("post", "/delete", {"paths": [str(library.source)]}),
    ]:
        response = client.request(method, endpoint, json=body)
        assert response.status_code == 409, endpoint
    assert library.source.read_bytes() == b"source stays on disk"
    assert library.collection_calls == []
    assert library.clears == 0
    assert library.removed_roots == []

    pending.pop()()
    assert library.lease is None
    assert library.releases == 1


@pytest.mark.parametrize("path", ["", 123, "missing-folder-for-preflight"])
def test_invalid_preflight_releases_writer(folder_api, path):
    client, library, pending = folder_api
    if path == "missing-folder-for-preflight":
        path = str(Path(library.folders["root"]["path"]) / path)

    response = client.post("/folders", json={"path": path})

    assert response.status_code == 400
    assert library.lease is None
    assert library.reservations == library.releases == 1
    assert pending == []
    assert client.post("/folders/root/refresh").status_code == 200
    pending.pop()()


@pytest.mark.parametrize("endpoint", ["refresh", "reindex"])
def test_unknown_folder_releases_reserved_writer(folder_api, endpoint):
    client, library, pending = folder_api

    response = client.post(f"/folders/missing/{endpoint}")

    assert response.status_code == 404
    assert library.lease is None
    assert library.reservations == library.releases == 1
    assert pending == []
    assert client.delete("/folders/missing").status_code == 404
    assert client.post("/folders/root/refresh").status_code == 200
    pending.pop()()


def test_worker_failure_releases_writer_for_later_work(folder_api):
    client, library, pending = folder_api
    library.fail_worker = True
    assert client.post("/folders/root/refresh").status_code == 200

    pending.pop()()

    assert library.lease is None
    assert library.releases == 1
    library.fail_worker = False
    assert client.post("/folders/root/refresh").status_code == 200
    pending.pop()()
    assert len(library.index_calls) == 2
    assert all(call[2] is True for call in library.index_calls)
    assert library.reservations == library.releases == 2


@pytest.mark.parametrize("endpoint", ["/reindex", "/index", "/folders/root/reindex"])
def test_reindex_only_forces_selected_folder_without_global_clear(folder_api, endpoint):
    client, library, pending = folder_api
    path = library.folders["root"]["path"]
    response = client.post(endpoint, json={"path": path, "resume": False})
    assert response.status_code == 200

    pending.pop()()

    assert library.index_calls[0][:2] == (path, False)
    assert library.clears == 0
    assert library.removed_roots == []
    assert library.lease is None


def test_remove_folder_preserves_source_and_only_removes_root(folder_api):
    client, library, pending = folder_api

    response = client.delete("/folders/root")

    assert response.status_code == 200
    assert library.source.read_bytes() == b"source stays on disk"
    assert library.removed_roots == ["root"]
    assert library.index_calls == []
    assert library.collection_calls == []
    assert library.clears == 0
    assert library.lease is None
    assert pending == []


def test_search_scope_is_validated_before_text_or_image_retrieval(folder_api):
    client, library, _ = folder_api

    assert client.post("/search", json={"query": "forest", "root_id": "missing"}).status_code == 404
    assert client.post(
        "/search-by-image", data={"image_path": str(library.source), "root_id": "missing"}
    ).status_code == 404
    assert library.search_calls == library.image_calls == []

    response = client.post("/search", json={"query": "forest", "top_k": 3, "root_id": "root"})
    assert response.status_code == 200
    assert library.search_calls == [("forest", 3, {"root_id": "root"})]
    response = client.post(
        "/search-by-image", data={"image_path": str(library.source), "root_id": "root", "top_k": 4}
    )
    assert response.status_code == 200
    assert library.image_calls[0]["root_id"] == "root"
    assert library.image_calls[0]["top_k"] == 4


def test_unscoped_search_keeps_backend_call_compatible(folder_api):
    client, library, _ = folder_api

    assert client.post("/search", json={"query": "forest", "top_k": 2}).status_code == 200
    assert library.search_calls == [("forest", 2, {})]
    assert client.post("/search-by-image", data={"image_path": str(library.source)}).status_code == 200
    assert "root_id" not in library.image_calls[0]


def test_random_browse_filters_collection_before_sampling(folder_api):
    client, library, _ = folder_api

    assert client.get("/api/random?root_id=missing").status_code == 404
    assert library.collection_calls == []
    response = client.get("/api/random?root_id=root")

    assert response.status_code == 200
    assert response.json()["images"][0]["path"] == str(library.source)
    assert library.collection_calls == [{"include": ["metadatas"], "where": {"root_id": "root"}}]


def test_random_browse_does_not_require_a_cached_folder_count(folder_api):
    client, library, _ = folder_api
    del library.folders["root"]["count"]

    response = client.get("/api/random?root_id=root")

    assert response.status_code == 200
    assert response.json()["images"][0]["path"] == str(library.source)
    assert response.json()["total"] == 1


def test_random_subfolder_sample_filters_before_sampling_without_model_or_atlas(
    folder_api, monkeypatch,
):
    import random
    import fern.server as server

    client, library, _ = folder_api
    library.model_ready = False
    root = Path(library.folders["root"]["path"])
    directory = root / "trips"
    expected = [directory / "one.jpg", directory / "nested" / "two.jpg"]
    paths = [*expected, root / "trips-other" / "three.jpg", root / "four.jpg"]
    metadatas = [
        {"path": str(path), "root_id": "root", "width": 12, "height": 8}
        for path in paths
    ]
    metadatas.extend([
        {"path": str(directory / "clip.mp4"), "media_kind": "video"},
        {"path": str(directory / "preview.jpg"), "preview_path": "cached-preview.jpg"},
    ])
    monkeypatch.setattr(
        library.collection, "get",
        lambda **kwargs: {"ids": list(map(str, range(len(metadatas)))), "metadatas": metadatas},
    )
    sampled = []

    def sample(population, count):
        sampled.extend(meta["path"] for meta in population)
        return population[:count]

    def unexpected_projection():
        raise AssertionError("Random browsing must not build the atlas")

    monkeypatch.setattr(random, "sample", sample)
    monkeypatch.setattr(server, "_build_atlas_points", unexpected_projection)

    response = client.get(
        "/api/random", params={"root_id": "root", "directory": str(directory), "count": 1},
    )

    assert response.status_code == 200
    assert sampled == list(map(str, expected))
    assert [image["path"] for image in response.json()["images"]] == [str(expected[0])]
    assert response.json()["total"] == 2


@pytest.mark.parametrize("scope", ["missing_root", "relative", "outside"])
def test_random_subfolder_rejects_invalid_scope_before_reading_records(folder_api, scope):
    client, library, _ = folder_api
    root = Path(library.folders["root"]["path"])
    params = {"root_id": "root", "directory": str(root / "trips")}
    if scope == "missing_root":
        del params["root_id"]
    elif scope == "relative":
        params["directory"] = "trips"
    else:
        params["directory"] = str(root.parent / "outside")

    response = client.get("/api/random", params=params)

    assert response.status_code == 400
    assert library.collection_calls == []


@pytest.mark.parametrize("cache_state", ["current", "stale", "busy"])
def test_search_returns_cached_position_and_cluster_together(folder_api, monkeypatch, cache_state):
    import fern.server as server

    client, library, _ = folder_api
    path = str(library.source)
    position = [0.2, -0.4, 0.6]
    server.atlas_cache.update(
        key=server._atlas_key(),
        positions={path: position},
        point_clusters={path: 7},
    )
    candidate = server.SearchCandidate(
        id=path, path=library.source, retrieval_score=0.8,
        metadata={"width": 12, "height": 8},
    )
    monkeypatch.setattr(library, "search_candidates", lambda *args, **kwargs: [candidate])

    def unexpected_projection():
        raise AssertionError("Search must not build the atlas")

    monkeypatch.setattr(server, "_build_atlas_points", unexpected_projection)
    if cache_state == "stale":
        library.collection.metadata["revision"] = 1
    if cache_state == "busy":
        server.atlas_cache_lock.acquire()
    try:
        response = client.post("/search", json={"query": "forest", "root_id": "root"})
    finally:
        if cache_state == "busy":
            server.atlas_cache_lock.release()

    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["position"] == (position if cache_state == "current" else None)
    assert result["cluster"] == (7 if cache_state == "current" else None)


def test_resolve_serve_folder_supports_id_root_subfolder_and_nested_root(tmp_path):
    import fern.server as server

    photos = tmp_path / "photos"
    trips = photos / "trips"
    beach = trips / "beach"
    unindexed = tmp_path / "unindexed"
    beach.mkdir(parents=True)
    unindexed.mkdir()

    instance = SimpleNamespace(
        list_folders=lambda: [
            {
                "id": "photos",
                "path": str(photos),
                "directories": [{"path": str(trips), "count": 2}],
            },
            {
                "id": "trips-root",
                "path": str(trips),
                "directories": [{"path": str(beach), "count": 1}],
            },
        ]
    )

    by_id = server.resolve_serve_folder(instance, "photos")
    assert by_id["root_id"] == "photos"
    assert by_id["directory"] is None
    assert by_id["path"] == str(photos)

    # Exact nested root match wins over parent root.
    exact_nested = server.resolve_serve_folder(instance, str(trips))
    assert exact_nested["root_id"] == "trips-root"
    assert exact_nested["directory"] is None

    # Subfolder resolves against deepest matching parent root.
    sub = server.resolve_serve_folder(instance, str(beach))
    assert sub["root_id"] == "trips-root"
    assert sub["directory"] == str(beach.resolve())
    assert sub["name"] == "beach"

    with pytest.raises(ValueError, match="fern embed"):
        server.resolve_serve_folder(instance, str(unindexed))

    with pytest.raises(ValueError, match="fern folders"):
        server.resolve_serve_folder(instance, "nonexistent-folder-id")


def test_locked_folder_mode_isolates_reads_search_media_and_mutations(
    monkeypatch, tmp_path
):
    import fern.server

    server = importlib.reload(fern.server)
    photos = tmp_path / "photos"
    trips = photos / "trips"
    other = tmp_path / "other"
    trips.mkdir(parents=True)
    other.mkdir(parents=True)

    trip_img = trips / "one.jpg"
    root_img = photos / "two.jpg"
    other_img = other / "three.jpg"
    for p in (trip_img, root_img, other_img):
        p.write_bytes(b"img-bytes")

    records_by_path = {
        str(trip_img): {"path": str(trip_img), "root_id": "photos", "width": 10, "height": 10},
        str(root_img): {"path": str(root_img), "root_id": "photos", "width": 10, "height": 10},
        str(other_img): {"path": str(other_img), "root_id": "other", "width": 10, "height": 10},
    }

    class MultiLibrary(StubLibrary):
        def __init__(self):
            super().__init__(photos, server.MutationBusyError)
            self.device = "cpu"
            self.model_name = "siglip-base"
            self.db_path = str(tmp_path / "db")
            self.is_indexing = False
            self.index_progress = {}
            self.reranker = server.NoOpReranker()
            self.folders = {
                "photos": {
                    "id": "photos",
                    "path": str(photos),
                    "include_media": False,
                    "last_run": None,
                    "count": 2,
                    "directories": [
                        {"path": str(photos), "count": 2},
                        {"path": str(trips), "count": 1},
                    ],
                },
                "other": {
                    "id": "other",
                    "path": str(other),
                    "include_media": False,
                    "last_run": None,
                    "count": 1,
                    "directories": [{"path": str(other), "count": 1}],
                },
            }

        def get_records(self, **kwargs):
            self.collection_calls.append(kwargs)
            where = kwargs.get("where") or {}
            ids = kwargs.get("ids")
            if ids:
                matched = [(i, records_by_path[i]) for i in ids if i in records_by_path]
            elif "path" in where:
                p = where["path"]
                matched = [(p, records_by_path[p])] if p in records_by_path else []
            elif "root_id" in where:
                rid = where["root_id"]
                matched = [(k, v) for k, v in records_by_path.items() if v["root_id"] == rid]
            else:
                matched = list(records_by_path.items())
            return {
                "ids": [k for k, _ in matched],
                "metadatas": [v for _, v in matched],
            }

        def search_candidates(self, query, top_k, **kwargs):
            self.search_calls.append((query, top_k, kwargs))
            return [
                server.SearchCandidate(
                    id=str(root_img), path=root_img, retrieval_score=0.9,
                    metadata={"width": 10, "height": 10},
                ),
                server.SearchCandidate(
                    id=str(trip_img), path=trip_img, retrieval_score=0.8,
                    metadata={"width": 10, "height": 10},
                ),
            ]

        def search_by_image(self, **kwargs):
            self.image_calls.append(kwargs)
            return [(str(root_img), 0.9), (str(trip_img), 0.8)]

        def get_image_dimensions(self, path, version=None):
            return (10, 10)

        def get_thumbnail_path(self, path, **kwargs):
            return path

        def find_duplicates(self, threshold=0.97):
            return [
                {"paths": [str(trip_img), str(other_img)], "avg_similarity": 0.99},
                {"paths": [str(trip_img), str(root_img)], "avg_similarity": 0.98},
            ]

        def get_image_base64(self, path):
            return "AAAA"

        def remove_images(self, paths, *, _lease=None):
            return len(paths), []

    library = MultiLibrary()
    monkeypatch.setattr(server, "searcher", library)
    monkeypatch.setattr(server, "locked_scope", server.resolve_serve_folder(library, str(trips)))

    summary = server.format_startup_summary(
        host="127.0.0.1",
        port=5000,
        db_path=library.db_path,
        searcher=library,
        stats={"total_images": 3, "collection_name": "test"},
        scope=server.locked_scope,
    )
    assert "Folder" in summary
    assert str(trips.resolve()) in summary
    assert "1 indexed asset" in summary

    with TestClient(server.app) as client:
        # Home HTML & status & info expose locked scope and scoped count
        home = client.get("/")
        assert home.status_code == 200
        assert "trips" in home.text

        status_data = client.get("/status").json()
        assert status_data["loaded"] == 1
        assert status_data["locked_scope"]["root_id"] == "photos"
        assert status_data["locked_scope"]["directory"] == str(trips.resolve())

        info_data = client.get("/api/info").json()
        assert info_data["total_images"] == 1
        assert info_data["locked_scope"]["name"] == "trips"

        # /folders returns only the locked root with filtered subdirectories
        folders_data = client.get("/folders").json()
        assert [f["id"] for f in folders_data["folders"]] == ["photos"]
        assert folders_data["folders"][0]["count"] == 1
        assert [d["path"] for d in folders_data["folders"][0]["directories"]] == [str(trips)]

        # Random browse forces locked subfolder and rejects other roots / outside directories
        rand_ok = client.get("/api/random")
        assert rand_ok.status_code == 200
        assert [img["path"] for img in rand_ok.json()["images"]] == [str(trip_img)]
        assert client.get("/api/random", params={"root_id": "other"}).status_code == 403
        assert client.get("/api/random", params={"directory": str(photos)}).status_code == 403

        # Search forces locked root + filters results strictly to locked subfolder
        search_ok = client.post("/search", json={"query": "sunset", "top_k": 5})
        assert search_ok.status_code == 200
        assert [r["path"] for r in search_ok.json()["results"]] == [str(trip_img)]
        assert library.search_calls[-1][2] == {"root_id": "photos"}
        assert client.post("/search", json={"query": "sunset", "root_id": "other"}).status_code == 403

        # Image search blocks outside image_path and filters results to locked subfolder
        assert (
            client.post("/search-by-image", data={"image_path": str(other_img)}).status_code == 403
        )
        assert (
            client.post("/search-by-image", data={"image_path": str(root_img)}).status_code == 403
        )
        img_search = client.post("/search-by-image", data={"image_path": str(trip_img)})
        assert img_search.status_code == 200
        assert [r["path"] for r in img_search.json()["results"]] == [str(trip_img)]

        # Media endpoints block files outside the served folder
        assert client.get("/api/image", params={"path": str(trip_img)}).status_code == 200
        assert client.get("/api/image", params={"path": str(root_img)}).status_code == 403
        assert client.get("/api/image", params={"path": str(other_img)}).status_code == 403
        assert client.get("/api/thumbnail", params={"path": str(trip_img)}).status_code == 200
        assert client.get("/api/thumbnail", params={"path": str(other_img)}).status_code == 403

        # Duplicates exclude items outside the served folder
        dups = client.post("/duplicates", json={"threshold": 0.95}).json()
        assert dups["groups"] == []

        # Mutations outside or altering library membership are forbidden
        assert client.post("/folders", json={"path": str(other)}).status_code == 403
        assert client.delete("/folders/photos").status_code == 403
        assert client.post("/folders/other/refresh").status_code == 403
        assert client.post("/folders/other/reindex").status_code == 403
        assert client.post("/clear").status_code == 403
        assert client.post("/index", json={"path": str(other)}).status_code == 403
        assert client.post("/reindex", json={"path": str(other)}).status_code == 403

        # Delete refuses files outside the served folder without touching disk
        del_out = client.post("/delete", json={"paths": [str(other_img), str(root_img)]}).json()
        assert del_out["deleted"] == 0
        assert len(del_out["failed"]) == 2
        assert other_img.exists()
        assert root_img.exists()

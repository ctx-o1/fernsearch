import importlib
import math
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


def _browser_server(monkeypatch):
    import fern.server

    return importlib.reload(fern.server)


def test_browser_service_adds_security_headers(monkeypatch):
    server = _browser_server(monkeypatch)

    with TestClient(server.app) as client:
        response = client.get("/status")

    assert response.status_code == 200
    assert "model_name" in response.json()
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "object-src 'none'" in response.headers["content-security-policy"]


@pytest.mark.parametrize("load_error", [None, "Model files are unavailable"])
def test_library_available_while_model_loads_and_after_failure(monkeypatch, load_error):
    server = _browser_server(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    metadata = {"path": "example.jpg", "width": 100, "height": 80}
    collection = SimpleNamespace(
        count=lambda: 1,
        metadata={},
        get=lambda **kwargs: {"ids": ["example.jpg"], "metadatas": [metadata]},
    )
    monkeypatch.setattr(
        server.LocalImageSearch, "_init_chroma",
        lambda instance: setattr(instance, "collection", collection),
    )

    def load_model(instance):
        entered.set()
        assert release.wait(5), "Test did not release the model loader"
        if load_error:
            raise RuntimeError(load_error)

    monkeypatch.setattr(server.LocalImageSearch, "_load_model", load_model)
    instance = server.LocalImageSearch(defer_model=True)
    monkeypatch.setattr(server, "searcher", instance)
    try:
        with TestClient(server.app) as client:
            assert entered.wait(5)
            status = client.get("/status").json()
            assert status["model_ready"] is False
            assert status["model_error"] is None
            assert status["loaded"] == 1
            assert client.get("/").status_code == 200
            assert client.get("/api/random").json()["images"][0]["path"] == "example.jpg"
            for endpoint in ("/search", "/search-by-image", "/index", "/reindex"):
                response = client.post(endpoint, json={})
                assert response.status_code == 503
                assert "still loading" in response.json()["detail"]

            release.set()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                status = client.get("/status").json()
                if status["model_ready"] or status["model_error"]:
                    break
                time.sleep(0.01)
            assert status["model_ready"] is (load_error is None)
            assert status["model_error"] == load_error
            assert len(client.get("/api/random").json()["images"]) == 1
            if load_error:
                for endpoint in ("/search", "/search-by-image", "/index", "/reindex"):
                    response = client.post(endpoint, json={})
                    assert response.status_code == 503
                    assert load_error in response.json()["detail"]
            else:
                monkeypatch.setattr(instance, "search_candidates", lambda *args: [])
                response = client.post("/search", json={"query": "forest"})
                assert response.status_code == 200
                assert response.json()["results"] == []
    finally:
        release.set()


def test_local_search_still_loads_model_eagerly_by_default(monkeypatch):
    server = _browser_server(monkeypatch)
    loaded = []
    monkeypatch.setattr(server.LocalImageSearch, "_init_chroma", lambda instance: None)
    monkeypatch.setattr(
        server.LocalImageSearch, "_load_model", lambda instance: loaded.append(instance)
    )
    instance = server.LocalImageSearch()
    assert loaded == [instance]
    assert instance.model_ready is True
    assert instance.model_error is None


def test_embedding_atlas_returns_cached_bounded_3d_projection(monkeypatch):
    server = _browser_server(monkeypatch)
    calls = []
    paths = [f"image-{index:02d}.jpg" for index in range(30)]
    embeddings = [
        [float(index % 4 == axis) + index / 100 for axis in range(4)]
        for index in range(len(paths))
    ]

    def get_records(**kwargs):
        calls.append(kwargs)
        start = kwargs.get("offset", 0)
        end = start + kwargs.get("limit", len(paths))
        return {
            "ids": paths[start:end],
            "embeddings": embeddings[start:end],
            "metadatas": [
                {"path": path, "width": 120, "height": 80}
                for path in paths[start:end]
            ],
        }

    collection = SimpleNamespace(
        count=lambda: len(paths),
        metadata={"last_indexed": "atlas-fixture"},
        get=get_records,
    )
    server.searcher = SimpleNamespace(
        collection=collection,
        model_ready=True,
        model_error=None,
        get_image_version=lambda path: "v1",
        get_image_dimensions=lambda path, version: (120, 80),
        get_stats=lambda: {"total_images": len(paths)},
    )

    with TestClient(server.app) as client:
        first = client.get("/api/atlas?limit=24")
        repeated = client.get("/api/atlas?limit=24")
        second = client.get("/api/atlas?offset=24&limit=24")

    assert first.status_code == 200
    assert first.json() == repeated.json()
    assert len(calls) == 1
    assert first.json()["projection"] == "manifold-3d"
    assert first.json()["count"] == 24
    assert first.json()["total"] == len(paths)
    assert first.json()["has_more"] is True
    assert first.json()["next_offset"] == 24
    assert 1 <= len(first.json()["clusters"]) <= 10
    assert all(cluster["representative"] in paths for cluster in first.json()["clusters"])
    assert second.json()["count"] == 6
    assert second.json()["has_more"] is False
    points = first.json()["points"] + second.json()["points"]
    assert {point["path"] for point in points} == set(paths)
    for point in points:
        assert point["path"] in paths
        assert len(point["position"]) == 3
        assert all(math.isfinite(value) for value in point["position"])
        assert isinstance(point["cluster"], int)
        assert isinstance(point["neighbors"], list) and len(point["neighbors"]) >= 1
        for nb in point["neighbors"]:
            assert nb["path"] in paths and nb["path"] != point["path"]
            assert isinstance(nb["mutual"], bool)
            assert math.isfinite(nb["score"])
        assert "embeddings" not in point


def test_atlas_projection_uses_one_scale_without_hard_clipping(monkeypatch):
    server = _browser_server(monkeypatch)
    projection = server.np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [100.0, 0.0, 0.0]],
        dtype=server.np.float32,
    )

    normalised = server._normalise_atlas_projection(projection)

    assert normalised[-1, 0] > 1.0
    assert not server.np.isclose(normalised[-1, 0], 1.0)
    assert server.np.allclose(normalised[:, 1:], 0.0)


def test_native_missing_vector_error_returns_recovery_message_without_reset(monkeypatch):
    server = _browser_server(monkeypatch)

    def missing_vector(**kwargs):
        raise RuntimeError("Error executing plan: Internal error: Error finding id")

    server.searcher = SimpleNamespace(
        collection=SimpleNamespace(count=lambda: 1, metadata={}, get=missing_vector),
        model_ready=True,
        model_error=None,
    )
    with TestClient(server.app) as client:
        response = client.get("/api/atlas")
    assert response.status_code == 503
    assert "restart Fern" in response.json()["detail"]
    assert "No index data has been reset" in response.json()["detail"]

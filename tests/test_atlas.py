"""Unit tests for the 2.5D manifold layout and exact high-D cosine k-NN graph."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from fern.atlas import build_manifold_atlas, compute_cosine_knn, normalise_rows


def test_manifold_separates_semantic_islands_and_finds_mutual_kin():
    rng = np.random.default_rng(7)
    dim = 32
    # Create 4 well-separated semantic concepts in 32D space.
    centers = normalise_rows(rng.normal(size=(4, dim)).astype(np.float32))
    vectors = []
    labels = []
    paths = []
    for c in range(4):
        for i in range(12):
            vec = centers[c] + rng.normal(scale=0.06, size=dim).astype(np.float32)
            vectors.append(vec)
            labels.append(c)
            paths.append(f"c{c}_img{i:02d}.jpg")
    embeddings = np.stack(vectors)
    cluster_ids = np.asarray(labels, dtype=np.int16)

    positions, knn_idx, knn_sims, knn_mut, density, proj_name = build_manifold_atlas(
        embeddings, paths, cluster_ids, centers
    )

    assert proj_name == "manifold-3d"
    assert positions.shape == (48, 3)
    assert np.all(np.isfinite(positions))
    assert knn_idx.shape == (48, 6)
    assert np.all(density > 0.7)
    # True 3D volume: z axis carries genuine spread (not a flat 2D pancake).
    assert float(np.std(positions[:, 2])) > 0.15

    # Every image's top high-D neighbors should come from its true semantic cluster.
    for i in range(48):
        same_cluster = [cluster_ids[j] == cluster_ids[i] for j in knn_idx[i]]
        assert all(same_cluster)
        assert any(knn_mut[i])
        assert np.all(np.diff(knn_sims[i]) <= 1e-5)

    # In 3D manifold space, intra-cluster distances should be much smaller than inter-cluster distances.
    intra = []
    inter = []
    for c in range(4):
        pts = positions[cluster_ids == c]
        centroid = pts.mean(axis=0)
        intra.append(float(np.mean(np.linalg.norm(pts - centroid, axis=1))))
    centroids = np.stack([positions[cluster_ids == c].mean(axis=0) for c in range(4)])
    for a in range(4):
        for b in range(a + 1, 4):
            inter.append(float(np.linalg.norm(centroids[a] - centroids[b])))
    assert np.mean(intra) < np.mean(inter) * 0.45


def test_cosine_knn_flags_mutual_neighbors_accurately():
    # Two tight pairs + one distant point.
    vecs = normalise_rows(
        np.asarray(
            [
                [1.0, 0.01, 0.0, 0.0],
                [1.0, 0.02, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.01],
                [0.0, 0.0, 1.0, 0.02],
                [0.5, 0.5, 0.5, 0.5],
            ],
            dtype=np.float32,
        )
    )
    indices, sims, mutual, _ = compute_cosine_knn(vecs, k=2)
    assert indices[0, 0] == 1 and mutual[0, 0]
    assert indices[1, 0] == 0 and mutual[1, 0]
    assert indices[2, 0] == 3 and mutual[2, 0]
    assert indices[3, 0] == 2 and mutual[3, 0]
    assert sims[0, 0] > 0.99


def test_scoped_atlas_filters_neighbor_links_to_visible_folder(monkeypatch, tmp_path):
    import fern.server

    server = importlib.reload(fern.server)
    folder_a = tmp_path / "a"
    folder_b = tmp_path / "b"
    folder_a.mkdir()
    folder_b.mkdir()

    a1, a2 = str(folder_a / "1.jpg"), str(folder_a / "2.jpg")
    b1 = str(folder_b / "1.jpg")
    # Make a1 and b1 almost identical so b1 is a1's #1 global neighbor.
    vecs = [
        [1.0, 0.01, 0.0, 0.0],
        [0.95, 0.25, 0.0, 0.0],
        [1.0, 0.02, 0.0, 0.0],
    ]
    paths = [a1, a2, b1]
    metas = [
        {"path": a1, "root_id": "a", "width": 10, "height": 10},
        {"path": a2, "root_id": "a", "width": 10, "height": 10},
        {"path": b1, "root_id": "b", "width": 10, "height": 10},
    ]

    collection = SimpleNamespace(
        count=lambda: 3,
        metadata={"last_indexed": "scope-test"},
        get=lambda **kwargs: {"ids": paths, "embeddings": vecs, "metadatas": metas},
    )
    folders = {
        "a": {"id": "a", "path": str(folder_a), "count": 2, "directories": []},
        "b": {"id": "b", "path": str(folder_b), "count": 1, "directories": []},
    }
    server.searcher = SimpleNamespace(
        collection=collection,
        model_ready=True,
        model_error=None,
        get_folder=lambda rid: folders[rid],
        list_folders=lambda: list(folders.values()),
    )

    with TestClient(server.app) as client:
        unscoped = client.get("/api/atlas").json()
        a1_global = next(p for p in unscoped["points"] if p["path"] == a1)
        assert any(nb["path"] == b1 for nb in a1_global["neighbors"])

        scoped = client.get("/api/atlas", params={"root_id": "a"}).json()
        assert {p["path"] for p in scoped["points"]} == {a1, a2}
        for point in scoped["points"]:
            assert all(nb["path"] in {a1, a2} for nb in point["neighbors"])
        assert all(c["representative"] in {a1, a2} for c in scoped["clusters"])

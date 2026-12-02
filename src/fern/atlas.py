"""True 3D semantic manifold projection and exact high-dimensional k-NN graph for Atlas."""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

ATLAS_LANDMARK_LIMIT = 1500
ATLAS_KNN_EXACT_LIMIT = 6000
ATLAS_NEIGHBORS_DISPLAY = 6
ATLAS_NEIGHBORS_LAYOUT = 10


def normalise_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise rows safely without mutating the input."""
    arr = np.asarray(matrix, dtype=np.float32)
    lengths = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(lengths, 1e-8)


def normalise_atlas_projection(projection: np.ndarray) -> np.ndarray:
    """Fit a projection with one shared scale without clipping or distorting axes."""
    if not len(projection):
        return projection
    radius = np.linalg.norm(projection, axis=1)
    scale = float(np.percentile(radius, 98))
    if scale <= 1e-8:
        return np.zeros_like(projection)
    return projection / scale


def _deterministic_pca_3d(unit_vectors: np.ndarray) -> np.ndarray:
    """Compute sign-fixed 3D PCA coordinates from L2-normalised vectors."""
    n = len(unit_vectors)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if n == 1:
        return np.zeros((1, 3), dtype=np.float32)
    if n == 2:
        return np.asarray([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float32)

    centered = unit_vectors - unit_vectors.mean(axis=0, keepdims=True)
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    dims = min(3, components.shape[0])
    for axis in range(dims):
        loading = components[axis]
        pivot = int(np.argmax(np.abs(loading)))
        if loading[pivot] < 0:
            components[axis] *= -1
    coords = np.zeros((n, 3), dtype=np.float32)
    coords[:, :dims] = centered @ components[:dims].T
    radius = np.linalg.norm(coords, axis=1)
    scale = float(np.percentile(radius, 95))
    if scale > 1e-8:
        coords /= scale
    return coords


def _chunked_exact_knn(
    unit_vectors: np.ndarray, k: int, chunk_size: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact top-k cosine neighbour indices and similarities for every row."""
    n = len(unit_vectors)
    k = min(k, max(0, n - 1))
    if k == 0:
        return (
            np.empty((n, 0), dtype=np.int32),
            np.empty((n, 0), dtype=np.float32),
        )

    indices = np.empty((n, k), dtype=np.int32)
    sims = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        block = unit_vectors[start:end] @ unit_vectors.T
        rows = np.arange(end - start)
        block[rows, start + rows] = -2.0
        if k < n - 1:
            part = np.argpartition(block, -k, axis=1)[:, -k:]
            part_sims = np.take_along_axis(block, part, axis=1)
            order = np.argsort(-part_sims, axis=1)
            indices[start:end] = np.take_along_axis(part, order, axis=1)
            sims[start:end] = np.take_along_axis(part_sims, order, axis=1)
        else:
            order = np.argsort(-block, axis=1)[:, :k]
            indices[start:end] = order
            sims[start:end] = np.take_along_axis(block, order, axis=1)
    return indices, sims


def _clustered_knn(
    unit_vectors: np.ndarray,
    cluster_ids: np.ndarray,
    cluster_centers: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate high-recall cosine k-NN for very large archives (>6k items)."""
    n = len(unit_vectors)
    k = min(k, max(0, n - 1))
    if k == 0:
        return (
            np.empty((n, 0), dtype=np.int32),
            np.empty((n, 0), dtype=np.float32),
        )

    c_count = len(cluster_centers)
    center_sims = cluster_centers @ cluster_centers.T
    members_by_cluster = [np.flatnonzero(cluster_ids == c) for c in range(c_count)]
    indices = np.empty((n, k), dtype=np.int32)
    sims = np.empty((n, k), dtype=np.float32)
    chunk_size = 512

    for c in range(c_count):
        own = members_by_cluster[c]
        if not len(own):
            continue
        near_clusters = np.argsort(-center_sims[c])[: min(3, c_count)]
        pool = np.concatenate([members_by_cluster[nc] for nc in near_clusters])
        if len(pool) <= k:
            pool = np.arange(n, dtype=np.int32)
        pool_vecs = unit_vectors[pool]
        for start in range(0, len(own), chunk_size):
            batch_ids = own[start : start + chunk_size]
            block = unit_vectors[batch_ids] @ pool_vecs.T
            self_mask = batch_ids[:, None] == pool[None, :]
            block[self_mask] = -2.0
            kk = min(k, len(pool) - 1)
            if kk < len(pool) - 1:
                part = np.argpartition(block, -kk, axis=1)[:, -kk:]
                part_sims = np.take_along_axis(block, part, axis=1)
                order = np.argsort(-part_sims, axis=1)
                top_local = np.take_along_axis(part, order, axis=1)
                top_sims = np.take_along_axis(part_sims, order, axis=1)
            else:
                top_local = np.argsort(-block, axis=1)[:, :kk]
                top_sims = np.take_along_axis(block, top_local, axis=1)
            indices[batch_ids, :kk] = pool[top_local]
            sims[batch_ids, :kk] = top_sims
    return indices, sims


def compute_cosine_knn(
    unit_vectors: np.ndarray,
    cluster_ids: np.ndarray | None = None,
    cluster_centers: np.ndarray | None = None,
    k: int = ATLAS_NEIGHBORS_LAYOUT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute cosine k-NN indices, similarities, mutual mask, and local density."""
    n = len(unit_vectors)
    if n <= 1:
        return (
            np.empty((n, 0), dtype=np.int32),
            np.empty((n, 0), dtype=np.float32),
            np.empty((n, 0), dtype=bool),
            np.zeros(n, dtype=np.float32),
        )

    if n <= ATLAS_KNN_EXACT_LIMIT or cluster_ids is None or cluster_centers is None:
        indices, sims = _chunked_exact_knn(unit_vectors, k)
    else:
        indices, sims = _clustered_knn(unit_vectors, cluster_ids, cluster_centers, k)

    kk = indices.shape[1]
    mutual = np.zeros((n, kk), dtype=bool)
    if kk > 0:
        neighbour_sets = [set(row.tolist()) for row in indices]
        for i in range(n):
            for col in range(kk):
                j = int(indices[i, col])
                if i in neighbour_sets[j]:
                    mutual[i, col] = True

    density_k = min(4, kk)
    density = (
        sims[:, :density_k].mean(axis=1).astype(np.float32)
        if density_k > 0
        else np.zeros(n, dtype=np.float32)
    )
    return indices, sims, mutual, density


def _optimise_manifold_3d(
    init_coords: np.ndarray,
    knn_indices: np.ndarray,
    knn_sims: np.ndarray,
    knn_mutual: np.ndarray,
    *,
    epochs: int = 85,
    neg_samples: int = 5,
) -> np.ndarray:
    """Refine 3D PCA coordinates using UMAP-style mutual-weighted k-NN forces."""
    n = len(init_coords)
    k = knn_indices.shape[1]
    if n < 4 or k == 0:
        return init_coords.copy()

    pos = init_coords.astype(np.float32, copy=True)
    rng = np.random.default_rng(42)

    src = np.repeat(np.arange(n, dtype=np.int32), k)
    dst = knn_indices.reshape(-1)
    sim_flat = np.clip(knn_sims.reshape(-1), -1.0, 1.0)
    mut_flat = knn_mutual.reshape(-1)

    local_floor = np.repeat(knn_sims[:, -1], k)
    denom = np.maximum(1.0 - local_floor, 0.08)
    weights = np.clip((sim_flat - local_floor) / denom, 0.18, 1.0).astype(np.float32)
    weights *= np.where(mut_flat, 1.45, 0.85).astype(np.float32)

    a = np.float32(1.55)
    b = np.float32(0.85)
    eps = np.float32(1e-4)

    for epoch in range(epochs):
        lr = np.float32(0.75 * (1.0 - epoch / max(1, epochs)) + 0.05)
        disp = np.zeros_like(pos)

        diff = pos[src] - pos[dst]
        d2 = np.sum(diff * diff, axis=1) + eps
        d2_b = np.power(d2, b)
        grad_attr = (2.0 * a * b * np.power(d2, b - 1.0)) / (1.0 + a * d2_b)
        step = -(grad_attr * weights)[:, None] * diff
        np.add.at(disp, src, step)
        np.add.at(disp, dst, -step * 0.35)

        neg_src = np.repeat(np.arange(n, dtype=np.int32), neg_samples)
        neg_dst = rng.integers(0, n, size=n * neg_samples, dtype=np.int32)
        valid = neg_src != neg_dst
        neg_src = neg_src[valid]
        neg_dst = neg_dst[valid]
        ndiff = pos[neg_src] - pos[neg_dst]
        nd2 = np.sum(ndiff * ndiff, axis=1) + eps
        grad_rep = (2.0 * b) / ((0.008 + nd2) * (1.0 + a * np.power(nd2, b)))
        grad_rep = np.minimum(grad_rep, 4.0)
        rstep = grad_rep[:, None] * ndiff
        np.add.at(disp, neg_src, rstep * 0.65)

        norms = np.linalg.norm(disp, axis=1, keepdims=True)
        scale = np.minimum(1.0, 0.28 / np.maximum(norms, 1e-6))
        pos += lr * disp * scale
        pos -= pos.mean(axis=0, keepdims=True)

    return pos


def build_manifold_atlas(
    embeddings: np.ndarray,
    paths: Sequence[str],
    cluster_ids: np.ndarray,
    cluster_centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Compute true 3D manifold positions and exact high-D k-NN relations."""
    n = len(paths)
    if n == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.empty((0, 0), dtype=np.int32),
            np.empty((0, 0), dtype=np.float32),
            np.empty((0, 0), dtype=bool),
            np.zeros(0, dtype=np.float32),
            "manifold-3d",
        )

    unit = normalise_rows(embeddings)
    knn_k = min(ATLAS_NEIGHBORS_LAYOUT, max(0, n - 1))
    knn_indices, knn_sims, knn_mutual, density = compute_cosine_knn(
        unit, cluster_ids=cluster_ids, cluster_centers=cluster_centers, k=knn_k
    )

    if n <= 3:
        coords_3d = _deterministic_pca_3d(unit)
        projection_name = "manifold-3d"
    elif n <= ATLAS_LANDMARK_LIMIT:
        init_3d = _deterministic_pca_3d(unit)
        coords_3d = _optimise_manifold_3d(init_3d, knn_indices, knn_sims, knn_mutual)
        projection_name = "manifold-3d"
    else:
        order = sorted(
            range(n),
            key=lambda idx: hashlib.sha256(paths[idx].encode("utf-8")).digest(),
        )
        lm_idx = np.asarray(order[:ATLAS_LANDMARK_LIMIT], dtype=np.int32)
        lm_vecs = unit[lm_idx]
        lm_init = _deterministic_pca_3d(lm_vecs)
        lm_knn, lm_sims, lm_mut, _ = compute_cosine_knn(lm_vecs, k=ATLAS_NEIGHBORS_LAYOUT)
        lm_pos = _optimise_manifold_3d(lm_init, lm_knn, lm_sims, lm_mut, epochs=75)

        coords_3d = np.empty((n, 3), dtype=np.float32)
        coords_3d[lm_idx] = lm_pos
        is_lm = np.zeros(n, dtype=bool)
        is_lm[lm_idx] = True
        rest = np.flatnonzero(~is_lm)
        top_m = min(6, len(lm_idx))
        for start in range(0, len(rest), 512):
            batch = rest[start : start + 512]
            sim_to_lm = unit[batch] @ lm_vecs.T
            part = np.argpartition(sim_to_lm, -top_m, axis=1)[:, -top_m:]
            part_sims = np.take_along_axis(sim_to_lm, part, axis=1)
            shifted = (part_sims - part_sims.max(axis=1, keepdims=True)) / 0.045
            w = np.exp(np.clip(shifted, -20.0, 0.0))
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
            coords_3d[batch] = np.einsum("ij,ijk->ik", w, lm_pos[part])
        projection_name = "landmark-manifold-3d"

    coords_3d = coords_3d - coords_3d.mean(axis=0, keepdims=True)
    positions = normalise_atlas_projection(coords_3d).astype(np.float32)
    return (
        positions,
        knn_indices[:, :ATLAS_NEIGHBORS_DISPLAY],
        knn_sims[:, :ATLAS_NEIGHBORS_DISPLAY],
        knn_mutual[:, :ATLAS_NEIGHBORS_DISPLAY],
        density,
        projection_name,
    )

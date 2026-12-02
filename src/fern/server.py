"""FastAPI server for Fern with a ChromaDB backend."""

import argparse
import hashlib
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urlencode

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
import numpy as np
from starlette.concurrency import run_in_threadpool
import uvicorn

import fern
from fern.atlas import (
    build_manifold_atlas,
    normalise_atlas_projection,
    normalise_rows,
)
from fern.diagnostics import debug_enabled
from fern.embed import (
    AVAILABLE_MODELS,
    CHROMA_DB_PATH,
    DEFAULT_MODEL,
    LocalImageSearch,
)
from fern.reranker import DEFAULT_MODEL as DEFAULT_RERANKER_MODEL
from fern.reranker import NoOpReranker, Qwen3VLReranker, SearchCandidate
from fern.paths import resolve_db_path
from fern.folders import (
    MutationBusyError,
    canonical_path,
    path_in_folder,
    stored_path_in_folder,
)

def _initialize_search_model(instance):
    """Prepare inference without blocking access to the indexed library."""
    try:
        instance._load_model()
        if not isinstance(instance.reranker, NoOpReranker):
            instance.reranker.preload()
    except Exception as error:
        instance.model_error = str(error) or type(error).__name__
        print(f"Fern could not load the AI model: {instance.model_error}", file=sys.stderr)
    else:
        instance.model_ready = True


@asynccontextmanager
async def lifespan(app):
    if searcher is not None and not searcher.model_ready and not searcher.model_error:
        threading.Thread(
            target=_initialize_search_model, args=(searcher,), daemon=True
        ).start()
    yield


app = FastAPI(title="Fern", version="2.0.0", lifespan=lifespan)


@app.middleware("http")
async def browser_security(request: Request, call_next):
    """Add browser defenses to the local web service."""
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "media-src 'self' blob:; "
        "connect-src 'self'; "
        "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; "
        "form-action 'self'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response

# Templates - check package directory first, then current directory
PACKAGE_DIR = Path(fern.__file__).parent
TEMPLATE_DIRS = [
    PACKAGE_DIR / "templates",
    Path.cwd() / "templates",
]
templates_dir = next((d for d in TEMPLATE_DIRS if d.exists()), TEMPLATE_DIRS[1])
templates = Jinja2Templates(directory=str(templates_dir))

# Global instance
searcher: Optional[LocalImageSearch] = None
model_name: str = DEFAULT_MODEL
locked_scope: Optional[dict] = None
atlas_cache = {
    "key": None, "points": [], "positions": {}, "point_clusters": {},
    "point_neighbors": {}, "clusters": [], "projection": "manifold-3d"
}
atlas_cache_lock = threading.Lock()
ATLAS_SCAN_PAGE = 2048
ATLAS_FIT_SAMPLE = 2048


def _normalise_atlas_projection(projection: np.ndarray) -> np.ndarray:
    """Fit the cloud with one shared scale without clipping or distorting axes."""
    return normalise_atlas_projection(projection)


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    return normalise_rows(matrix)


def _fit_cosine_clusters(matrix: np.ndarray, cluster_count: int) -> np.ndarray:
    """Fit deterministic spherical k-means centers to a representative sample."""
    matrix = _normalise_rows(matrix.astype(np.float32, copy=False))
    centers = [matrix[0]]
    nearest_similarity = matrix @ centers[0]
    for _ in range(1, cluster_count):
        next_index = int(np.argmin(nearest_similarity))
        centers.append(matrix[next_index])
        nearest_similarity = np.maximum(nearest_similarity, matrix @ centers[-1])
    centers = np.stack(centers)

    for _ in range(8):
        assignments = np.argmax(matrix @ centers.T, axis=1)
        updated = []
        for cluster in range(cluster_count):
            members = matrix[assignments == cluster]
            updated.append(members.mean(axis=0) if len(members) else centers[cluster])
        next_centers = _normalise_rows(np.stack(updated))
        if np.allclose(next_centers, centers, atol=1e-5):
            centers = next_centers
            break
        centers = next_centers
    return centers


def _atlas_points():
    """Return a stable, cached 3D PCA projection of indexed visual embeddings."""
    with atlas_cache_lock:
        return _build_atlas_points()


def _atlas_snapshot():
    """Keep the points and their cluster descriptions from the same build."""
    with atlas_cache_lock:
        try:
            points = _build_atlas_points()
        except MutationBusyError:
            # Browsing may keep using the last complete map while the same
            # process indexes. Never read a changing vector segment to rebuild it.
            identity = (getattr(searcher, "db_path", None), getattr(searcher, "collection_name", None))
            key = atlas_cache["key"]
            if key is None or key[:2] != identity or not atlas_cache["points"]:
                raise
            points = atlas_cache["points"]
        return points, atlas_cache["clusters"], atlas_cache["projection"]


def _atlas_key(unit_count=None):
    metadata = searcher.collection.metadata or {}
    return (
        getattr(searcher, "db_path", None),
        getattr(searcher, "collection_name", None),
        searcher.collection.count() if unit_count is None else unit_count,
        getattr(searcher, "revision", metadata.get("revision", 0)),
        metadata.get("last_indexed"),
    )


def _read_atlas_units():
    """Take a bounded vector snapshot under the shared mutation reservation."""
    acquire = getattr(searcher, "acquire_mutation", None)
    lease = acquire() if acquire is not None else None
    try:
        unit_count = searcher.collection.count()
        cache_key = _atlas_key(unit_count)
        unique = {}
        for offset in range(0, unit_count, ATLAS_SCAN_PAGE):
            records = searcher.collection.get(
                limit=min(ATLAS_SCAN_PAGE, unit_count - offset),
                offset=offset,
                include=["embeddings", "metadatas"],
            )
            embeddings = records.get("embeddings")
            record_ids = records.get("ids") or []
            metadatas = records.get("metadatas") or []
            if embeddings is None:
                continue
            for unit_id, embedding, item in zip(record_ids, embeddings, metadatas):
                if not item or not item.get("path"):
                    continue
                path = str(item["path"])
                media_kind = str(item.get("media_kind", "image"))
                representative_rank = -1 if media_kind == "image" else int(item.get("unit_index", 0))
                previous = unique.get(path)
                if previous is not None and previous[0] <= representative_rank:
                    continue
                unique[path] = (
                    representative_rank, str(unit_id),
                    np.asarray(embedding, dtype=np.float32), dict(item),
                )
        return cache_key, unique
    finally:
        if lease is not None:
            searcher.release_mutation(lease)


def _build_atlas_points():
    """Build one projection from a consistent, reserved vector snapshot."""
    if searcher is None:
        return []

    cache_key = _atlas_key()
    if atlas_cache["key"] == cache_key:
        return atlas_cache["points"]

    # Release the database reservation before the CPU-heavy PCA calculation.
    cache_key, unique = _read_atlas_units()

    if not unique:
        atlas_cache.update(
            key=cache_key, points=[], positions={}, point_clusters={},
            point_neighbors={}, clusters=[], projection="manifold-3d"
        )
        return []

    paths = sorted(unique, key=lambda path: (path.casefold(), path))
    if len(paths) > ATLAS_FIT_SAMPLE:
        fit_paths = sorted(
            paths,
            key=lambda path: hashlib.sha256(path.encode("utf-8")).digest(),
        )[:ATLAS_FIT_SAMPLE]
    else:
        fit_paths = paths

    fit_matrix = np.stack([unique[path][2] for path in fit_paths])
    cluster_count = min(len(fit_paths), min(10, max(4, round(np.sqrt(len(paths) / 300)))))
    cluster_centers = _fit_cosine_clusters(fit_matrix, cluster_count)

    all_embeddings = np.stack([unique[path][2] for path in paths])
    unit_all = _normalise_rows(all_embeddings)
    if len(paths) >= 3:
        cluster_sims = unit_all @ cluster_centers.T
        cluster_ids = np.argmax(cluster_sims, axis=1).astype(np.int16)
    else:
        cluster_ids = np.arange(len(paths), dtype=np.int16)
        cluster_sims = np.eye(len(paths), cluster_count, dtype=np.float32)

    projection, knn_indices, knn_sims, knn_mutual, density, projection_name = (
        build_manifold_atlas(all_embeddings, paths, cluster_ids, cluster_centers)
    )

    cluster_reps = {}
    for c in range(cluster_count):
        members = np.flatnonzero(cluster_ids == c)
        if len(members):
            best_idx = int(members[int(np.argmax(cluster_sims[members, c]))])
            cluster_reps[c] = paths[best_idx]

    points = []
    for idx, (path, position, cluster_id) in enumerate(zip(paths, projection, cluster_ids)):
        unused_rank, unit_id, unused_embedding, item = unique[path]
        width = int(item.get("width", 0))
        height = int(item.get("height", 0))
        version = str(item.get("file_hash", ""))
        media_kind = str(item.get("media_kind", "image"))
        unit_id = str(unit_id)
        asset_id = str(item.get("asset_id", ""))
        thumbnail_url = (
            f"/api/preview/{quote(unit_id, safe='')}"
            if media_kind != "image" and unit_id
            else f"/api/thumbnail?{urlencode({'path': path, 'v': version, 'size': 384, 'quality': 84})}"
        )
        neighbors = [
            {
                "path": paths[int(nb_idx)],
                "score": round(float(nb_sim), 4),
                "mutual": bool(nb_mut),
            }
            for nb_idx, nb_sim, nb_mut in zip(
                knn_indices[idx], knn_sims[idx], knn_mutual[idx]
            )
        ]
        points.append(
            {
                "path": path,
                "root_id": item.get("root_id"),
                "width": width,
                "height": height,
                "media_kind": media_kind,
                "thumbnail_url": thumbnail_url,
                "asset_url": (
                    f"/api/asset/{quote(asset_id, safe='')}"
                    if media_kind != "image" and asset_id
                    else f"/api/image?{urlencode({'path': path})}"
                ),
                "cluster": int(cluster_id),
                "position": [round(float(value), 5) for value in position],
                "density": round(float(density[idx]), 4),
                "neighbors": neighbors,
            }
        )

    cluster_sizes = np.bincount(cluster_ids, minlength=cluster_count)
    clusters = [
        {
            "id": cluster,
            "label": f"region {cluster + 1:02d}",
            "count": int(cluster_sizes[cluster]),
            "representative": cluster_reps.get(cluster),
        }
        for cluster in range(cluster_count)
    ]
    atlas_cache.update(
        # A concurrent write may finish while projection is being computed. Such a
        # snapshot can be displayed, but must be rebuilt on the next request.
        key=cache_key if _atlas_key() == cache_key else None,
        points=points,
        positions={point["path"]: point["position"] for point in points},
        point_clusters={point["path"]: point["cluster"] for point in points},
        point_neighbors={point["path"]: point["neighbors"] for point in points},
        clusters=clusters,
        projection=projection_name,
    )
    return points


def require_model_ready():
    if searcher is None or not searcher.model_ready:
        error = searcher.model_error if searcher else None
        detail = (
            f"AI model could not load: {error}. You can still browse your library."
            if error
            else "AI model is still loading. You can browse your library while it loads."
        )
        raise HTTPException(status_code=503, detail=detail)


def _require_library():
    if searcher is None:
        raise HTTPException(status_code=503, detail="Search not initialized")
    return searcher


def _folder_scope(root_id):
    """Validate a saved root before any inference or scoped record access."""
    instance = _require_library()
    if not isinstance(root_id, str) or not root_id:
        raise HTTPException(status_code=400, detail="Folder ID must be a nonempty string")
    try:
        return instance.get_folder(root_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


def resolve_serve_folder(instance, target: str) -> dict:
    """Resolve a saved folder ID, registered root path, or indexed subfolder."""
    cleaned = str(target or "").strip()
    if not cleaned:
        raise ValueError("Folder must not be empty")
    folders = instance.list_folders()
    for folder in folders:
        if folder["id"] == cleaned:
            root_path = str(folder["path"])
            return {
                "root_id": str(folder["id"]),
                "directory": None,
                "root_path": root_path,
                "path": root_path,
                "name": Path(root_path).name or root_path,
            }
    resolved = canonical_path(cleaned)
    resolved_key = os.path.normcase(str(resolved))
    for folder in folders:
        root_canonical = canonical_path(folder["path"])
        if os.path.normcase(str(root_canonical)) == resolved_key:
            root_path = str(folder["path"])
            return {
                "root_id": str(folder["id"]),
                "directory": None,
                "root_path": root_path,
                "path": root_path,
                "name": Path(root_path).name or root_path,
            }
    matching_parents = [
        (canonical_path(folder["path"]), folder)
        for folder in folders
        if path_in_folder(resolved, canonical_path(folder["path"]))
    ]
    if matching_parents:
        _, folder = max(matching_parents, key=lambda pair: len(pair[0].parts))
        if not resolved.is_dir():
            has_indexed = any(
                stored_path_in_folder(entry.get("path", ""), str(resolved))
                for entry in (folder.get("directories") or [])
            )
            if not has_indexed:
                raise ValueError(f"Subfolder not found: {resolved}")
        root_path = str(folder["path"])
        dir_path = str(resolved)
        return {
            "root_id": str(folder["id"]),
            "directory": dir_path,
            "root_path": root_path,
            "path": dir_path,
            "name": Path(dir_path).name or dir_path,
        }
    if resolved.is_dir():
        raise ValueError(
            f'Folder is not indexed in this library: {resolved}. Run: fern embed "{resolved}"'
        )
    raise ValueError(
        f"Unknown folder or directory not found: {cleaned}. Run 'fern folders' to list saved folders."
    )


def _enforce_scope(root_id: Optional[str] = None, directory: Optional[str] = None):
    """Force requests inside the served folder when server is folder-locked."""
    if locked_scope is None:
        return root_id, directory
    locked_root = locked_scope["root_id"]
    locked_dir = locked_scope.get("directory")
    if root_id is not None and root_id != locked_root:
        raise HTTPException(status_code=403, detail="Server is locked to a single folder")
    effective_root = locked_root
    if locked_dir is not None:
        if directory is None:
            effective_dir = locked_dir
        else:
            if not Path(directory).is_absolute():
                raise HTTPException(
                    status_code=400, detail="Directory scope must be an absolute path"
                )
            if not path_in_folder(directory, locked_dir):
                raise HTTPException(
                    status_code=403, detail="Directory is outside the served folder"
                )
            effective_dir = str(Path(directory).expanduser().resolve())
    else:
        effective_dir = directory
    return effective_root, effective_dir


def _path_in_locked_scope(path: str, root_id: Optional[str] = None) -> bool:
    """Return True when a record belongs to the locked folder (or unlocked)."""
    if locked_scope is None:
        return True
    if root_id is not None and root_id != locked_scope["root_id"]:
        return False
    return stored_path_in_folder(path, locked_scope["path"])


def _scoped_asset_count(instance) -> int:
    """Return indexed asset count for the active scope (locked or full library)."""
    if instance is None:
        return 0
    if locked_scope is None:
        return int((instance.get_stats() or {}).get("total_images", 0))
    locked_root = locked_scope["root_id"]
    locked_dir = locked_scope.get("directory")
    if locked_dir is None:
        for folder in instance.list_folders():
            if folder["id"] == locked_root:
                return int(folder.get("count", 0))
    records = instance.collection.get(
        where={"root_id": locked_root}, include=["metadatas"]
    )
    paths = {
        meta["path"]
        for meta in ((records or {}).get("metadatas") or [])
        if meta
        and meta.get("path")
        and (locked_dir is None or stored_path_in_folder(meta["path"], locked_dir))
    }
    return len(paths)


def _filter_results_to_directory(results, directory: Optional[str], top_k: int):
    """Filter SearchCandidate or (path, score) results to a locked subfolder."""
    if directory is None:
        return results[:top_k]
    filtered = []
    for item in results:
        path = str(item.path) if isinstance(item, SearchCandidate) else str(item[0])
        if stored_path_in_folder(path, directory):
            filtered.append(item)
            if len(filtered) >= top_k:
                break
    return filtered


def _start_folder_index(*, path=None, root_id=None, resume=True, include_media=False):
    """Reserve the writer before registration and handing work to a thread."""
    require_model_ready()
    instance = _require_library()
    if not isinstance(resume, bool) or not isinstance(include_media, bool):
        raise HTTPException(status_code=400, detail="Indexing options must be booleans")
    lease = None
    try:
        lease = instance.acquire_mutation()
        if root_id is not None:
            folder = _folder_scope(root_id)
            path = folder["path"]
            include_media = bool(folder.get("include_media", False))
        if not isinstance(path, str) or not path.strip():
            raise ValueError("Folder path must be a nonempty string")
        folder = instance.register_folder(path, include_media=include_media, _lease=lease)

        def run_indexing():
            try:
                instance.index_images(
                    folder["path"], resume=resume, include_media=include_media, _lease=lease
                )
            except Exception as error:
                print(f"Folder indexing failed: {error}", file=sys.stderr)
            finally:
                instance.release_mutation(lease)

        threading.Thread(target=run_indexing, daemon=True).start()
    except Exception as error:
        if lease is not None:
            instance.release_mutation(lease)
        if isinstance(error, MutationBusyError):
            raise HTTPException(status_code=409, detail=str(error)) from error
        if isinstance(error, (ValueError, OSError)):
            raise HTTPException(status_code=400, detail=str(error)) from error
        raise
    return {"success": True, "message": "Indexing started", "folder": folder}


def format_startup_summary(*, host, port, db_path, searcher, stats, reranker=None, scope=None):
    """Return the concise readiness summary shown after initialization."""
    total_assets = int(stats.get("total_images", 0))
    total_units = int(stats.get("total_visual_units", total_assets))
    library = (
        f"{total_assets:,} indexed asset{'s' if total_assets != 1 else ''}"
        if total_assets
        else "No indexed assets — add a folder from Library"
    )
    rows = [
        ("Address", f"http://{host}:{port}"),
        ("Device", str(searcher.device).upper()),
        ("Model", str(searcher.model_name)),
    ]
    if scope is not None:
        scoped_count = _scoped_asset_count(searcher)
        rows.append(
            (
                "Folder",
                f"{scope['path']} ({scoped_count:,} indexed asset{'s' if scoped_count != 1 else ''})",
            )
        )
    else:
        rows.append(("Library", library))
        if total_units != total_assets:
            rows.append(("Search units", f"{total_units:,}"))
    rows.extend(
        [
            ("Collection", str(stats.get("collection_name", "—"))),
            ("Database", str(db_path)),
        ]
    )
    if reranker is not None:
        rows.append(("Reranker", str(reranker.model_name)))
    label_width = max(len(label) for label, _ in rows)
    details = "\n".join(
        f"  {label:<{label_width}}  {value}" for label, value in rows
    )
    readiness = (
        "Fern is ready"
        if searcher.model_ready
        else "Fern library is ready — AI model loading in the background"
    )
    return f"{readiness}\n{details}\n\nPress Ctrl+C to stop."


def format_search_results(results):
    """Format search results for API response."""
    formatted = []
    # Reuse an already-built map without making ordinary search wait for PCA.
    positions = {}
    point_clusters = {}
    point_neighbors = {}
    if atlas_cache_lock.acquire(blocking=False):
        try:
            if atlas_cache["key"] is not None and atlas_cache["key"] == _atlas_key():
                positions = atlas_cache["positions"]
                point_clusters = atlas_cache["point_clusters"]
                point_neighbors = atlas_cache.get("point_neighbors", {})
        finally:
            atlas_cache_lock.release()
    for result in results:
        if isinstance(result, SearchCandidate):
            path = str(result.path)
            metadata = dict(result.metadata)
            retrieval_score = result.retrieval_score
            rerank_score = metadata.get("rerank_score")
            score = float(rerank_score) if rerank_score is not None else retrieval_score
            reranked = bool(metadata.get("reranked", False))
            retrieval_rank = int(metadata.get("retrieval_rank", 0))
            final_rank = int(metadata.get("final_rank", 0))
            media_kind = result.media_kind
            width = int(metadata.get("width", 0))
            height = int(metadata.get("height", 0))
            asset_id = str(metadata.get("asset_id", ""))
            thumbnail_url = (
                f"/api/preview/{quote(result.id, safe='')}"
                if media_kind != "image"
                else None
            )
            asset_url = (
                f"/api/asset/{quote(asset_id, safe='')}"
                if media_kind != "image" and asset_id
                else f"/api/image?{urlencode({'path': path})}"
            )
            matched_at_ms = round((result.timestamp_seconds or 0) * 1000)
            unit_id = result.id
        else:
            path, score = result
            retrieval_score = score
            rerank_score = None
            reranked = False
            retrieval_rank = 0
            final_rank = 0
            media_kind = "image"
            width = height = 0
            asset_id = ""
            thumbnail_url = None
            asset_url = f"/api/image?{urlencode({'path': path})}"
            matched_at_ms = 0
            unit_id = ""

        version = searcher.get_image_version(path)
        if width <= 0 or height <= 0:
            width, height = searcher.get_image_dimensions(path, version)
        if thumbnail_url is None:
            thumbnail_url = f"/api/thumbnail?{urlencode({'path': path, 'v': version, 'size': 640, 'quality': 90})}"
        raw_neighbors = point_neighbors.get(path)
        neighbors = (
            [nb for nb in raw_neighbors if _path_in_locked_scope(nb["path"])]
            if raw_neighbors is not None and locked_scope is not None
            else raw_neighbors
        )
        formatted.append(
            {
                "path": path,
                "score": score,
                "retrieval_score": retrieval_score,
                "rerank_score": rerank_score,
                "reranked": reranked,
                "retrieval_rank": retrieval_rank,
                "final_rank": final_rank,
                "rank_delta": retrieval_rank - final_rank,
                "width": width,
                "height": height,
                "thumbnail_url": thumbnail_url,
                "asset_url": asset_url,
                "asset_id": asset_id,
                "unit_id": unit_id,
                "media_kind": media_kind,
                "matched_at_ms": matched_at_ms,
                "position": positions.get(path),
                "cluster": point_clusters.get(path),
                "neighbors": neighbors,
            }
        )
    return formatted


def reranker_status(results):
    """Expose reranker activity and fallback errors without hiding search results."""
    reranker = searcher.reranker
    enabled = not isinstance(reranker, NoOpReranker)
    error = getattr(reranker, "last_error", None)
    return {
        "enabled": enabled,
        "model": getattr(reranker, "model_name", None),
        "loaded": bool(getattr(reranker, "loaded", False)),
        "limit": getattr(reranker, "max_candidates", 0),
        "reranked_count": sum(
            bool(result.metadata.get("reranked", False))
            for result in results
            if isinstance(result, SearchCandidate)
        ),
        "error": str(error) if error else None,
    }


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the main HTML page."""
    current_model = searcher.model_name if searcher else model_name
    total_images = _scoped_asset_count(searcher) if searcher else 0

    template = templates.env.get_template("index.html")
    html = template.render(
        request=request,
        model_name=str(current_model),
        model_type="CLIP",
        total_images=total_images,
        locked_scope=locked_scope,
    )
    return HTMLResponse(content=html)


@app.get("/api/info")
async def api_info():
    """Return current model and database info."""
    stats = searcher.get_stats() if searcher else {}
    return {
        "model_name": stats.get("model_name", model_name),
        "collection_name": stats.get("collection_name", ""),
        "model_type": "CLIP",
        "db_path": getattr(searcher, "db_path", None),
        "total_images": _scoped_asset_count(searcher) if searcher else 0,
        "locked_scope": locked_scope,
        "available_models": AVAILABLE_MODELS,
        "default_model": DEFAULT_MODEL,
    }


@app.get("/api/stats")
async def api_stats():
    """Return detailed database statistics."""
    if not searcher:
        return {"error": "Search not initialized"}

    stats = searcher.get_stats()
    return {
        "total_images": _scoped_asset_count(searcher),
        "model_name": stats.get("model_name", ""),
        "collection_name": stats.get("collection_name", ""),
        "last_indexed": stats.get("last_indexed"),
        "locked_scope": locked_scope,
    }


@app.post("/search")
def search(data: dict):
    """Search images by text query."""
    require_model_ready()
    query = data.get("query", "")
    root_id, directory = _enforce_scope(data.get("root_id"), data.get("directory"))
    if root_id is not None:
        _folder_scope(root_id)
    top_k = data.get("top_k", 200)
    top_k = min(int(top_k), 500)
    fetch_k = min(max(top_k * 4, 200), 500) if directory is not None else top_k

    start = time.time()

    try:
        results = (
            searcher.search_candidates(query, fetch_k, root_id=root_id)
            if root_id is not None
            else searcher.search_candidates(query, fetch_k)
        )
        results = _filter_results_to_directory(results, directory, top_k)
    except Exception as e:
        print(f"Search error: {e}")
        return {"results": [], "error": str(e)}

    return {
        "results": format_search_results(results),
        "reranker": reranker_status(results),
        "time_ms": int((time.time() - start) * 1000),
    }


@app.post("/search-by-image")
async def search_by_image(
    image: Optional[UploadFile] = File(None),
    image_path: Optional[str] = Form(None),
    top_k: int = Form(200),
    exclude_self: str = Form("true"),
    root_id: Optional[str] = Form(None),
):
    """Image-to-image search endpoint."""
    require_model_ready()
    root_id, directory = _enforce_scope(root_id, None)
    if root_id is not None:
        _folder_scope(root_id)
    if image_path and locked_scope is not None and not _path_in_locked_scope(image_path):
        raise HTTPException(status_code=403, detail="Image is outside the served folder")
    start = time.time()
    top_k = min(top_k, 500)
    fetch_k = min(max(top_k * 4, 200), 500) if directory is not None else top_k
    exclude_self_bool = exclude_self.lower() == "true"
    scope = {"root_id": root_id} if root_id is not None else {}

    try:
        if image_path:
            results = searcher.search_by_image(
                image_path=image_path, top_k=fetch_k, exclude_self=exclude_self_bool,
                **scope,
            )
        elif image:
            image_data = await image.read()
            results = searcher.search_by_image(
                image_data=image_data,
                top_k=fetch_k,
                exclude_self=False,
                **scope,
            )
        else:
            return {"results": [], "error": "No image provided"}
        results = _filter_results_to_directory(results, directory, top_k)

    except Exception as e:
        print(f"Image search error: {e}")
        return {"results": [], "error": str(e)}

    return {
        "results": format_search_results(results),
        "time_ms": int((time.time() - start) * 1000),
    }


@app.post("/duplicates")
async def find_duplicates(data: dict):
    """Find duplicate images in the indexed collection."""
    start = time.time()

    threshold = float(data.get("threshold", 0.97))
    threshold = max(0.5, min(1.0, threshold))

    try:
        duplicate_groups = searcher.find_duplicates(threshold=threshold)

        formatted_groups = []
        for group in duplicate_groups:
            group_paths = [
                path for path in group["paths"] if _path_in_locked_scope(path)
            ]
            if len(group_paths) < 2:
                continue
            images = []
            best_path = max(
                group_paths,
                key=lambda p: os.path.getsize(p) if os.path.exists(p) else 0,
            )
            for path in group_paths:
                img_b64 = searcher.get_image_base64(path)
                if img_b64:
                    images.append(
                        {
                            "path": path,
                            "name": os.path.basename(path),
                            "image": img_b64,
                            "is_representative": path == best_path,
                        }
                    )

            if len(images) < 2:
                continue

            if not any(img["is_representative"] for img in images):
                images[0]["is_representative"] = True

            formatted_groups.append(
                {
                    "count": len(images),
                    "avg_similarity": group["avg_similarity"],
                    "images": images,
                }
            )

        return {
            "groups": formatted_groups,
            "total_groups": len(formatted_groups),
            "total_duplicate_images": sum(g["count"] for g in formatted_groups),
            "threshold": threshold,
            "time_ms": int((time.time() - start) * 1000),
        }

    except Exception as e:
        print(f"Duplicate detection error: {e}")
        return {"groups": [], "error": str(e)}


@app.get("/folders")
def list_folders():
    """Browse registered folders even while the AI model is unavailable."""
    instance = _require_library()
    folders = instance.list_folders()
    if locked_scope is None:
        return {"folders": folders}
    locked_root = locked_scope["root_id"]
    locked_dir = locked_scope.get("directory")
    scoped = []
    for folder in folders:
        if folder["id"] != locked_root:
            continue
        entry = dict(folder)
        if locked_dir is not None:
            entry["directories"] = [
                directory
                for directory in (folder.get("directories") or [])
                if directory.get("path")
                and stored_path_in_folder(directory["path"], locked_dir)
            ]
            entry["count"] = _scoped_asset_count(instance)
        scoped.append(entry)
    return {"folders": scoped, "locked_scope": locked_scope}


@app.post("/folders")
def add_folder(data: dict):
    if locked_scope is not None:
        raise HTTPException(status_code=403, detail="Server is locked to a single folder")
    return _start_folder_index(
        path=data.get("path"), include_media=data.get("include_media", False)
    )


@app.post("/folders/{root_id}/refresh")
def refresh_folder(root_id: str):
    if locked_scope is not None and root_id != locked_scope["root_id"]:
        raise HTTPException(status_code=403, detail="Server is locked to a single folder")
    return _start_folder_index(root_id=root_id)


@app.post("/folders/{root_id}/reindex")
def rebuild_folder(root_id: str):
    if locked_scope is not None and root_id != locked_scope["root_id"]:
        raise HTTPException(status_code=403, detail="Server is locked to a single folder")
    return _start_folder_index(root_id=root_id, resume=False)


@app.delete("/folders/{root_id}")
def remove_folder(root_id: str):
    """Remove indexed records and generated previews, preserving source files."""
    if locked_scope is not None:
        raise HTTPException(status_code=403, detail="Server is locked to a single folder")
    instance = _require_library()
    _folder_scope(root_id)
    lease = None
    try:
        lease = instance.acquire_mutation()
        instance.remove_folder(root_id, _lease=lease)
        return {"success": True}
    except MutationBusyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    finally:
        if lease is not None:
            instance.release_mutation(lease)


@app.post("/index")
def index_folder(data: dict):
    """Compatibility alias for registering and refreshing one folder."""
    if locked_scope is not None:
        path = data.get("path")
        if not isinstance(path, str) or not path.strip():
            raise HTTPException(status_code=403, detail="Server is locked to a single folder")
        if os.path.normcase(str(canonical_path(path))) != os.path.normcase(
            str(canonical_path(locked_scope["root_path"]))
        ):
            raise HTTPException(status_code=403, detail="Server is locked to a single folder")
    return _start_folder_index(
        path=data.get("path"), resume=data.get("resume", True),
        include_media=data.get("include_media", False),
    )


@app.post("/reindex")
def reindex_folder(data: dict):
    """Force fresh embeddings for one folder without clearing other roots."""
    if locked_scope is not None:
        path = data.get("path")
        if not isinstance(path, str) or not path.strip():
            raise HTTPException(status_code=403, detail="Server is locked to a single folder")
        if os.path.normcase(str(canonical_path(path))) != os.path.normcase(
            str(canonical_path(locked_scope["root_path"]))
        ):
            raise HTTPException(status_code=403, detail="Server is locked to a single folder")
    return _start_folder_index(
        path=data.get("path"), resume=False,
        include_media=data.get("include_media", False),
    )


@app.post("/clear")
def clear_database():
    """Clear indexed records while retaining the registered folders."""
    if locked_scope is not None:
        raise HTTPException(status_code=403, detail="Server is locked to a single folder")
    instance = _require_library()
    lease = None
    try:
        lease = instance.acquire_mutation()
        return {"success": instance.clear_database(_lease=lease)}
    except MutationBusyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        if lease is not None:
            instance.release_mutation(lease)


@app.post("/delete")
def delete_images(data: dict):
    """Delete images from disk and database."""
    paths = data.get("paths", [])
    if not paths:
        return {"deleted": 0, "failed": []}

    if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
        raise HTTPException(status_code=400, detail="Paths must be a list of strings")
    instance = _require_library()
    lease = None
    try:
        # Reserve before touching source files, not just before the index update.
        lease = instance.acquire_mutation()
        failed = []
        deleted = []
        for path in paths:
            try:
                indexed = instance.collection.get(
                    where={"path": path},
                    limit=1,
                    include=["metadatas"] if locked_scope is not None else [],
                )
                if not indexed or not indexed.get("ids"):
                    raise ValueError("Path is not indexed")
                if locked_scope is not None:
                    meta = (indexed.get("metadatas") or [{}])[0] or {}
                    if not _path_in_locked_scope(path, meta.get("root_id")):
                        raise ValueError("Path is outside the served folder")
                os.remove(path)
                deleted.append(path)
            except Exception as error:
                failed.append({"path": path, "error": str(error)})
        if deleted:
            _, index_failures = instance.remove_images(deleted, _lease=lease)
            failed.extend(
                {"path": path, "error": "Source removed; index cleanup failed"}
                for path in index_failures
            )
        return {"deleted": len(deleted), "failed": failed}
    except MutationBusyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    finally:
        if lease is not None:
            instance.release_mutation(lease)


@app.get("/status")
async def status():
    """Return current indexing status."""
    stats = searcher.get_stats() if searcher else {}

    return {
        "indexing": searcher.is_indexing if searcher else False,
        "progress": searcher.index_progress if searcher else {},
        "loaded": _scoped_asset_count(searcher) if searcher else 0,
        "model_name": stats.get("model_name", ""),
        "collection_name": stats.get("collection_name", ""),
        "model_ready": searcher.model_ready if searcher else False,
        "model_error": searcher.model_error if searcher else None,
        "locked_scope": locked_scope,
    }


@app.get("/api/atlas")
async def get_embedding_atlas(
    offset: int = Query(0, ge=0),
    limit: int = Query(2000, ge=24, le=4000),
    root_id: Optional[str] = None,
    directory: Optional[str] = None,
):
    """Filter one global projection without changing its coordinates."""
    _require_library()
    root_id, directory = _enforce_scope(root_id, directory)
    folder = _folder_scope(root_id) if root_id is not None else None
    if directory is not None:
        if folder is None:
            raise HTTPException(status_code=400, detail="Directory scope requires a folder ID")
        if not Path(directory).is_absolute():
            raise HTTPException(status_code=400, detail="Directory scope must be an absolute path")
        if not path_in_folder(directory, folder["path"]):
            raise HTTPException(status_code=400, detail="Directory must be inside the selected folder")
        directory = str(Path(directory).expanduser().resolve())
    try:
        points, global_clusters, projection = await run_in_threadpool(_atlas_snapshot)
        if folder is not None:
            points = [point for point in points if point.get("root_id") == root_id]
        if directory is not None:
            points = [point for point in points if stored_path_in_folder(point["path"], directory)]
        visible_paths = {point["path"] for point in points}
        if folder is not None or directory is not None:
            points = [
                {
                    **point,
                    "neighbors": [
                        nb for nb in (point.get("neighbors") or []) if nb["path"] in visible_paths
                    ],
                }
                for point in points
            ]
        # Counts describe the visible subset; IDs and geometry remain global.
        cluster_counts = {}
        cluster_best = {}
        for point in points:
            cluster = point["cluster"]
            cluster_counts[cluster] = cluster_counts.get(cluster, 0) + 1
            best = cluster_best.get(cluster)
            if best is None or point.get("density", 0.0) > best[0]:
                cluster_best[cluster] = (point.get("density", 0.0), point["path"])
        clusters = [
            {
                **cluster,
                "count": cluster_counts[cluster["id"]],
                "representative": (
                    cluster.get("representative")
                    if cluster.get("representative") in visible_paths
                    else cluster_best[cluster["id"]][1]
                ),
            }
            for cluster in global_clusters if cluster["id"] in cluster_counts
        ]
        total = len(points)
        page = points[offset : offset + limit]
        next_offset = offset + len(page)
        has_more = next_offset < total
        return {
            "points": page,
            "count": len(page),
            "total": total,
            "offset": offset,
            "next_offset": next_offset if has_more else None,
            "has_more": has_more,
            "clusters": clusters,
            "projection": projection,
            "scope": {"root_id": root_id, "directory": directory},
            "folder_scope": root_id,
            "updating": bool(getattr(searcher, "is_indexing", False)),
        }
    except MutationBusyError as error:
        raise HTTPException(
            status_code=503,
            detail="The atlas is updating. Wait for folder indexing to finish, then retry.",
            headers={"Retry-After": "2"},
        ) from error
    except Exception as error:
        print(f"Atlas projection error: {error}")
        if "error finding id" in str(error).lower():
            raise HTTPException(
                status_code=503,
                detail=(
                    "Chroma could not read indexed vectors. If CLI indexing ran while "
                    "this server was open, let indexing finish and restart Fern. "
                    "No index data has been reset."
                ),
            ) from error
        raise HTTPException(status_code=500, detail="Could not build embedding atlas") from error


@app.get("/api/image")
async def get_image(path: str = Query(...)):
    """Serve full resolution image file."""
    if not path:
        raise HTTPException(status_code=400, detail="Path required")

    indexed = searcher.collection.get(
        where={"path": path},
        limit=1,
        include=["metadatas"] if locked_scope is not None else [],
    )
    if not indexed or not indexed.get("ids"):
        raise HTTPException(status_code=404, detail="Image is not indexed")
    if locked_scope is not None:
        meta = (indexed.get("metadatas") or [{}])[0] or {}
        if not _path_in_locked_scope(path, meta.get("root_id")):
            raise HTTPException(status_code=403, detail="Image is outside the served folder")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(path)


@app.get("/api/thumbnail")
def get_thumbnail(
    path: str = Query(...),
    size: int = Query(640, ge=128, le=1024),
    quality: int = Query(90, ge=70, le=95),
):
    """Serve a cached thumbnail for an indexed image."""
    if not searcher:
        raise HTTPException(status_code=503, detail="Search not initialized")

    indexed = searcher.collection.get(
        ids=[path], include=["metadatas"] if locked_scope is not None else []
    )
    if not indexed or path not in indexed.get("ids", []):
        raise HTTPException(status_code=404, detail="Image is not indexed")
    if locked_scope is not None:
        meta = (indexed.get("metadatas") or [{}])[0] or {}
        if not _path_in_locked_scope(path, meta.get("root_id")):
            raise HTTPException(status_code=403, detail="Image is outside the served folder")

    thumbnail_path = searcher.get_thumbnail_path(
        path,
        max_size=size,
        quality=quality,
    )
    if thumbnail_path is None:
        raise HTTPException(status_code=404, detail="Thumbnail unavailable")

    return FileResponse(
        thumbnail_path,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@app.get("/api/preview/{unit_id}")
def get_media_preview(unit_id: str):
    """Serve one generated preview only after resolving it through the index."""
    records = searcher.collection.get(ids=[unit_id], include=["metadatas"])
    metadatas = records.get("metadatas") or []
    if not metadatas or not metadatas[0].get("preview_path"):
        raise HTTPException(status_code=404, detail="Preview not found")
    if locked_scope is not None and not _path_in_locked_scope(
        str(metadatas[0].get("path", "")), metadatas[0].get("root_id")
    ):
        raise HTTPException(status_code=403, detail="Media is outside the served folder")
    preview = Path(str(metadatas[0]["preview_path"])).resolve()
    preview_root = (Path(searcher.db_path).resolve() / "media_previews")
    if preview_root not in preview.parents or not preview.is_file():
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(
        preview,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@app.get("/api/asset/{asset_id}")
def get_media_asset(asset_id: str):
    """Serve a source GIF/video after resolving its opaque indexed asset ID."""
    records = searcher.collection.get(
        where={"asset_id": asset_id}, limit=1, include=["metadatas"]
    )
    metadatas = records.get("metadatas") or []
    if not metadatas:
        raise HTTPException(status_code=404, detail="Asset not found")
    if locked_scope is not None and not _path_in_locked_scope(
        str(metadatas[0].get("path", "")), metadatas[0].get("root_id")
    ):
        raise HTTPException(status_code=403, detail="Asset is outside the served folder")
    source = Path(str(metadatas[0]["path"])).resolve()
    if not source.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(source)


@app.get("/api/random")
async def get_random_images(
    count: int = Query(50, ge=1),
    root_id: Optional[str] = None,
    directory: Optional[str] = None,
):
    """Return random images from the loaded index."""
    _require_library()
    root_id, directory = _enforce_scope(root_id, directory)
    folder = _folder_scope(root_id) if root_id is not None else None
    if directory is not None:
        if folder is None:
            raise HTTPException(status_code=400, detail="Directory scope requires a folder ID")
        if not Path(directory).is_absolute():
            raise HTTPException(status_code=400, detail="Directory scope must be an absolute path")
        if not path_in_folder(directory, folder["path"]):
            raise HTTPException(status_code=400, detail="Directory must be inside the selected folder")
        directory = str(Path(directory).expanduser().resolve())

    try:
        # Sample scoped metadata without loading vectors or projecting the atlas.
        import random

        result = searcher.collection.get(
            include=["metadatas"],
            **({"where": {"root_id": root_id}} if root_id is not None else {}),
        )

        stills = [
            meta
            for meta in ((result or {}).get("metadatas") or [])
            if meta
            and meta.get("path")
            and meta.get("media_kind", "image") == "image"
            and not meta.get("preview_path")
            and (directory is None or stored_path_in_folder(meta["path"], directory))
        ]
        total = len(stills)
        selected = random.sample(stills, min(count, 200, total))

        images = []
        for meta in selected:
            if not meta or "path" not in meta:
                continue
            path = meta["path"]
            version = searcher.get_image_version(path)
            width = int(meta.get("width", 0))
            height = int(meta.get("height", 0))
            if width <= 0 or height <= 0:
                width, height = searcher.get_image_dimensions(path, version)
            thumbnail_query = urlencode(
                {
                    "path": path,
                    "v": version,
                    "size": 640,
                    "quality": 90,
                }
            )
            images.append(
                {
                    "path": path,
                    "width": width,
                    "height": height,
                    "media_kind": "image",
                    "thumbnail_url": f"/api/thumbnail?{thumbnail_query}",
                    "asset_url": f"/api/image?{urlencode({'path': path})}",
                }
            )

        return {"images": images, "total": total}

    except Exception as e:
        print(f"Random images error: {e}")
        return {"images": [], "error": str(e)}


def main():
    """Main entry point for the server."""
    global searcher, model_name, locked_scope

    parser = argparse.ArgumentParser(description="CLIP Image Search Web UI")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show dependency warnings and diagnostic output",
    )
    parser.add_argument(
        "--port", "-p", type=int, default=5000, help="Port to run on (default: 5000)"
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Host to bind to (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--model",
        "-m",
        default=DEFAULT_MODEL,
        help=f"HuggingFace model name (default: {DEFAULT_MODEL})",
    )

    parser.add_argument(
        "--db-path",
        default=None,
        help=f"ChromaDB path (FERN_DB_PATH overrides default: {CHROMA_DB_PATH})",
    )
    parser.add_argument(
        "--folder",
        default=None,
        help="Serve only this saved folder ID, registered root path, or indexed subfolder",
    )
    parser.add_argument(
        "--list-models",
        "-l",
        action="store_true",
        help="List available models and exit",
    )
    parser.add_argument(
        "--reranker",
        nargs="?",
        const=DEFAULT_RERANKER_MODEL,
        help=(
            "Enable multimodal reranking and load it before enabling search "
            f"(default: {DEFAULT_RERANKER_MODEL})"
        ),
    )
    parser.add_argument(
        "--rerank-limit",
        type=int,
        default=30,
        help="Maximum candidates reranked per search (default: 30)",
    )

    args = parser.parse_args()

    if args.list_models:
        print("Available CLIP models:")
        print()
        for model in AVAILABLE_MODELS:
            model_type = "OpenAI" if model.startswith("openai/") else "LAION"
            marker = " (default)" if model == DEFAULT_MODEL else ""
            print(f"  {model} [{model_type}]{marker}")
        print()
        return

    try:
        args.db_path = str(resolve_db_path(args.db_path))
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))

    model_name = args.model
    locked_scope = None

    from fern import terminal as term

    if debug_enabled():
        term.info(f"Retrieval model: {args.model}")
        if args.reranker:
            term.info(f"Reranker model: {args.reranker}")
        term.info(f"Database: {args.db_path}")

    try:
        with term.status("Starting Fern…"):
            reranker = None
            if args.reranker:
                reranker = Qwen3VLReranker(
                    model_name=args.reranker,
                    max_candidates=args.rerank_limit,
                    failure_policy="passthrough",
                )
            searcher = LocalImageSearch(
                model_name=args.model,
                db_path=args.db_path,
                reranker=reranker,
                defer_model=True,
            )

            if args.folder:
                locked_scope = resolve_serve_folder(searcher, args.folder)

            stats = searcher.get_stats()

    except KeyboardInterrupt:
        term.interrupted("Startup cancelled.")
        sys.exit(130)
    except Exception as e:
        if debug_enabled():
            raise
        term.err(f"Fern could not start: {e}")
        sys.exit(1)

    term.print_startup_summary(
        format_startup_summary(
            host=args.host,
            port=args.port,
            db_path=args.db_path,
            searcher=searcher,
            stats=stats,
            reranker=reranker,
            scope=locked_scope,
        )
    )

    try:
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level="warning",
            access_log=False,
            lifespan="on",
        )
    except KeyboardInterrupt:
        term.interrupted("Server stopped.")
        sys.exit(130)


if __name__ == "__main__":
    main()

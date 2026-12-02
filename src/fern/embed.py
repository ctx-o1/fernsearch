"""LocalImageSearch - AI-powered local image search with CLIP and ChromaDB."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import queue
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import chromadb
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from fern.diagnostics import configure_transformers_output, debug_enabled
from fern.folders import (
    MutationLease,
    acquire_writer,
    canonical_path,
    claim_database,
    folder_id,
    path_in_folder,
    stored_path_in_folder,
    writer_busy,
)
from fern.media import DEFAULT_POLICY, SamplingPolicy, extract_visual_units
from fern.models import AVAILABLE_MODELS, DEFAULT_MODEL, list_available_models
from fern.paths import default_db_path, resolve_db_path
from fern.reranker import NoOpReranker, Reranker, SearchCandidate


_TORCH = None


def _torch():
    """Lazily import PyTorch so DB-only commands skip torch/CUDA startup."""
    global _TORCH
    if _TORCH is None:
        import torch as _mod

        _TORCH = _mod
    return _TORCH


def __getattr__(name: str):
    if name == "torch":
        return _torch()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ChromaDB settings
CHROMA_DB_PATH = str(default_db_path())


def _sanitize_collection_name(model_name: str) -> str:
    """
    Convert model name to a valid ChromaDB collection name.

    ChromaDB requires collection names to match: ^[a-zA-Z][a-zA-Z0-9_-]*$
    Example: "laion/CLIP-ViT-L-14-laion2B-s32B-b82K" -> "laion_clip_vit_l_14"
    """
    # Remove the org prefix (e.g., "laion/" or "openai/")
    name = model_name.split("/")[-1] if "/" in model_name else model_name

    # Replace hyphens with underscores, remove any non-alphanumeric chars except underscore
    name = re.sub(r"[^a-zA-Z0-9_]", "_", name)

    # Remove consecutive underscores
    name = re.sub(r"_+", "_", name)

    # Remove trailing underscores
    name = name.rstrip("_")

    # Ensure starts with letter (prepend 'img_' if needed)
    if name and not name[0].isalpha():
        name = "img_" + name

    # Limit length (ChromaDB has limits)
    name = name[:60]

    return name.lower()


class LocalImageSearch:
    """Local image search using CLIP embeddings stored in ChromaDB."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        db_path: str | os.PathLike[str] | None = None,
        reranker: Optional[Reranker] = None,
        media_policy: SamplingPolicy = DEFAULT_POLICY,
        defer_model: bool = False,
    ):
        self._device: Optional[str] = None
        self._dtype = None
        self.model_name = (
            model_name if model_name in AVAILABLE_MODELS else DEFAULT_MODEL
        )
        self.db_path = str(resolve_db_path(db_path))
        self.collection_name = _sanitize_collection_name(self.model_name)
        self.reranker = reranker or NoOpReranker()
        self.media_policy = media_policy
        self._asset_count_cache: Optional[int] = None
        self._asset_count_revision: Optional[int] = None
        self.model_ready = False
        self.model_error: Optional[str] = None

        # Progress tracking
        self.is_indexing = False
        self.index_progress = {"current": 0, "total": 0, "status": "idle"}

        # Initialize ChromaDB
        self._init_chroma()

        # Load model
        if not defer_model:
            self.ensure_model()

    @property
    def device(self) -> str:
        device = getattr(self, "_device", None)
        if device is None:
            torch = _torch()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._device = device
        return device

    @device.setter
    def device(self, value: str) -> None:
        self._device = value
        self._dtype = None

    @property
    def dtype(self):
        dtype = getattr(self, "_dtype", None)
        if dtype is None:
            dtype = self._model_dtype()
            self._dtype = dtype
        return dtype

    @dtype.setter
    def dtype(self, value) -> None:
        self._dtype = value

    def ensure_model(self) -> None:
        """Load the vision/text model on demand if it has not been loaded yet."""
        if not getattr(self, "model_ready", False):
            self._load_model()
            self.model_ready = True

    def _init_chroma(self) -> None:
        """Initialize ChromaDB client and collection for this model."""
        # A writer lock alone cannot keep separate embedded Chroma processes'
        # in-memory HNSW segments consistent. Claim before opening the runtime.
        claim_database(self.db_path)
        self.chroma_client = chromadb.PersistentClient(path=self.db_path)

        # Get or create collection for this specific model
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "model_name": self.model_name,
                "description": f"Image embeddings for {self.model_name}",
            },
        )

    def acquire_mutation(self) -> MutationLease:
        """Reserve this database's only writer before starting background work."""
        return acquire_writer(self.db_path)

    def release_mutation(self, lease: MutationLease) -> None:
        lease.release()

    @contextmanager
    def _mutation(self, lease=None):
        owned = lease is None
        lease = self.acquire_mutation() if owned else lease
        begun = False
        try:
            lease.begin(self.db_path)
            begun = True
            yield lease
        finally:
            if begun:
                lease.end()
            if owned:
                lease.release()

    def _collection_metadata(self) -> dict:
        # Chroma Collection.metadata is a snapshot. Refresh it so another
        # process's completed writes are visible before merging metadata.
        client = getattr(self, "chroma_client", None)
        if client is not None and hasattr(client, "get_collection"):
            return dict(client.get_collection(self.collection_name).metadata or {})
        return dict(self.collection.metadata or {})

    @property
    def revision(self) -> int:
        return int(self._collection_metadata().get("revision", 0))

    def _modify_metadata(self, updates: dict, *, bump: bool = False) -> None:
        metadata = self._collection_metadata()
        metadata.update(updates)
        if bump:
            metadata["revision"] = int(metadata.get("revision", 0)) + 1
        self.collection.modify(metadata=metadata)

    def _changed(self) -> None:
        self._asset_count_cache = None
        self._modify_metadata({}, bump=True)

    def _folder_registry(self) -> list[dict]:
        raw = self._collection_metadata().get("folders_json", "[]")
        try:
            folders = json.loads(str(raw))
        except (TypeError, ValueError) as error:
            raise ValueError("Folder registry is unreadable") from error
        if not isinstance(folders, list) or any(
            not isinstance(folder, dict) or not folder.get("id") or not folder.get("path")
            for folder in folders
        ):
            raise ValueError("Folder registry is unreadable")
        return folders

    def _save_folders(self, folders: list[dict], *, bump: bool = False) -> None:
        self._modify_metadata(
            {"folders_json": json.dumps(folders, ensure_ascii=True)}, bump=bump
        )

    def _folder_entry(self, root_id: str) -> dict:
        for folder in self._folder_registry():
            if folder["id"] == root_id:
                return folder
        raise ValueError(f"Unknown folder: {root_id}")

    def _folder_statistics(self, folders: list[dict]) -> dict:
        """Count catalog assets and directories without resolving source paths."""
        metadata = self._collection_metadata()
        revision = metadata.get("revision")
        # A missing revision cannot identify changes to a legacy/fake collection.
        # In particular, an empty result must not become a permanent zero count.
        key = (
            id(self.collection), revision,
            tuple(sorted((folder["id"], folder["path"]) for folder in folders)),
        )
        cached = getattr(self, "_folder_stats_cache", None)
        if revision is not None and cached is not None and cached[0] == key:
            return cached[1]

        roots = {folder["id"]: folder for folder in folders}
        assets = {identity: set() for identity in roots}
        parents = {identity: {} for identity in roots}
        records = self.collection.get(include=["metadatas"])
        for item in records.get("metadatas") or []:
            if not item or not item.get("path"):
                continue
            identity = item.get("root_id")
            folder = roots.get(identity)
            if folder is None or not stored_path_in_folder(item["path"], folder["path"]):
                continue
            path = os.path.normpath(item["path"])
            normalized = os.path.normcase(path)
            if normalized in assets[identity]:
                continue
            assets[identity].add(normalized)
            parent = os.path.dirname(path)
            parent_key = os.path.normcase(parent)
            group = parents[identity].setdefault(parent_key, [parent, 0])
            group[1] += 1

        statistics = {}
        for folder in folders:
            identity = folder["id"]
            root = os.path.normpath(folder["path"])
            root_key = os.path.normcase(root)
            directories = {root_key: {"path": folder["path"], "count": 0}}
            # All frames share a source path. All sources in one directory share
            # its ancestor walk, so filesystem depth is not multiplied by assets.
            for parent, count in parents[identity].values():
                while stored_path_in_folder(parent, root):
                    parent_key = os.path.normcase(parent)
                    directory = directories.setdefault(
                        parent_key, {"path": parent, "count": 0}
                    )
                    directory["count"] += count
                    if parent_key == root_key:
                        break
                    ancestor = os.path.dirname(parent)
                    if ancestor == parent:
                        break
                    parent = ancestor
            statistics[identity] = {
                "count": len(assets[identity]),
                "directories": sorted(
                    directories.values(), key=lambda entry: entry["path"].casefold()
                ),
            }

        # A writer may have finished a batch while metadata was being read.
        # Return this snapshot, but cache it only when its revision stayed stable.
        if revision is not None and self._collection_metadata().get("revision") == revision:
            self._folder_stats_cache = (key, statistics)
        return statistics

    def _folder_details(self, folder: dict, statistics=None, busy=None) -> dict:
        """Combine cached derived counts with the current registry/run state."""
        if statistics is None:
            statistics = self._folder_statistics(self._folder_registry())
        if busy is None:
            busy = writer_busy(self.db_path)
        last_run = folder.get("last_run")
        if last_run and last_run.get("status") == "running" and not busy:
            last_run = {**last_run, "status": "interrupted"}
        derived = statistics[folder["id"]]
        return {
            **folder,
            "available": Path(folder["path"]).is_dir(),
            "last_run": last_run,
            "count": derived["count"],
            "directories": [dict(entry) for entry in derived["directories"]],
        }

    def list_folders(self) -> list[dict]:
        folders = self._folder_registry()
        if not folders:
            return []
        statistics = self._folder_statistics(folders)
        busy = writer_busy(self.db_path)
        result = [self._folder_details(folder, statistics, busy) for folder in folders]
        return sorted(result, key=lambda folder: folder["path"].casefold())

    def get_folder(self, root_id: str) -> dict:
        """Look up a saved root without scanning any indexed assets."""
        return self._folder_entry(root_id)

    def _register_folder(self, path, include_media: bool) -> dict:
        root = canonical_path(path)
        if not root.is_dir():
            raise ValueError(f"Folder is not a readable directory: {root}")
        # Validate traversal access before persisting a root or touching vectors.
        with os.scandir(root) as entries:
            next(entries, None)
        identity = folder_id(root)
        folders = self._folder_registry()
        existing = None
        for folder in folders:
            if folder["id"] == identity:
                existing = folder
            elif path_in_folder(root, folder["path"]) or path_in_folder(folder["path"], root):
                raise ValueError(f"Folder overlaps an existing indexed folder: {folder['path']}")
        if existing is None:
            existing = {
                "id": identity, "path": str(root),
                "include_media": bool(include_media), "last_run": None,
            }
            folders.append(existing)
            self._save_folders(folders, bump=True)
        elif include_media and not existing.get("include_media", False):
            existing["include_media"] = True
            self._save_folders(folders, bump=True)

        # Existing image records predate folder registration. Adopt them without
        # changing embeddings or claiming records outside this canonical root.
        records = self.collection.get(include=["metadatas"])
        ids, metadatas = [], []
        for unit_id, meta in zip(records.get("ids") or [], records.get("metadatas") or []):
            if meta and meta.get("path") and not meta.get("root_id") and path_in_folder(meta["path"], root):
                ids.append(unit_id)
                metadatas.append({**meta, "root_id": identity})
        for start in range(0, len(ids), 500):
            self.collection.update(ids=ids[start:start + 500], metadatas=metadatas[start:start + 500])
            self._changed()
        return dict(existing)

    def register_folder(self, path, include_media: bool = False, *, _lease=None) -> dict:
        with self._mutation(_lease):
            folder = self._register_folder(path, include_media)
        return self._folder_details(self.get_folder(folder["id"]))

    def _set_folder_run(self, root_id: str, run: dict) -> None:
        folders = self._folder_registry()
        for folder in folders:
            if folder["id"] == root_id:
                folder["last_run"] = dict(run)
                break
        else:
            raise ValueError(f"Unknown folder: {root_id}")
        self._save_folders(folders)

    def _delete_previews(self, metadatas) -> None:
        if not any(meta and meta.get("preview_path") for meta in metadatas):
            return
        preview_root = Path(self.db_path) / "media_previews"
        current = self.collection.get(include=["metadatas"])
        sources = {
            str(canonical_path(meta["path"]))
            for meta in [*metadatas, *(current.get("metadatas") or [])]
            if meta and meta.get("path")
        }
        for meta in metadatas:
            if meta and meta.get("preview_path"):
                preview = canonical_path(str(meta["preview_path"]))
                if path_in_folder(preview, preview_root) and str(preview) not in sources:
                    preview.unlink(missing_ok=True)

    def remove_folder(self, root_id: str, *, _lease=None) -> dict:
        with self._mutation(_lease):
            folder = self._folder_entry(root_id)
            records = self.collection.get(where={"root_id": root_id}, include=["metadatas"])
            ids = records.get("ids") or []
            if ids:
                self.collection.delete(ids=ids)
                self._changed()
            self._delete_previews(records.get("metadatas") or [])
            self._save_folders(
                [entry for entry in self._folder_registry() if entry["id"] != root_id], bump=True
            )
            self._asset_count_cache = None
            return folder

    def _search_scope(self, root_id: Optional[str]) -> tuple[int, dict]:
        if root_id is None:
            return self.collection.count(), {}
        self._folder_entry(root_id)
        where = {"root_id": root_id}
        records = self.collection.get(where=where, include=[])
        return len(records.get("ids") or []), {"where": where}

    def _model_dtype(self):
        """Select optimal inference precision for the active device."""
        torch = _torch()
        if self.device == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32

    def _move_inputs(self, inputs: dict) -> dict:
        """Move processor outputs to the active device and inference dtype."""
        torch = _torch()
        dtype = self.dtype
        non_blocking = self.device == "cuda"
        moved = {}
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                if value.is_floating_point():
                    moved[key] = value.to(
                        device=self.device, dtype=dtype, non_blocking=non_blocking
                    )
                else:
                    moved[key] = value.to(
                        device=self.device, non_blocking=non_blocking
                    )
            else:
                moved[key] = value.to(self.device)
        return moved

    def _load_model(self) -> None:
        """Load CLIP model and processor using Auto classes."""
        torch = _torch()
        from transformers import AutoModel, AutoProcessor

        configure_transformers_output()
        self.dtype = self._model_dtype()
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if debug_enabled():
            print(
                f"Loading CLIP model ({self.model_name}) on {self.device} ({self.dtype})..."
            )

        self.model = AutoModel.from_pretrained(
            self.model_name, low_cpu_mem_usage=True, dtype=self.dtype
        ).to(self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model.eval()
        if debug_enabled():
            print(f"[OK] Model loaded on {self.device} ({self.dtype})")

    def _extract_tensor(
        self, model_output: Union["torch.Tensor", object]
    ):
        """Safely extract tensor from model output."""
        torch = _torch()
        if isinstance(model_output, torch.Tensor):
            return model_output
        if hasattr(model_output, "pooler_output"):
            return model_output.pooler_output
        elif hasattr(model_output, "last_hidden_state"):
            return model_output.last_hidden_state[:, 0, :]
        elif isinstance(model_output, (tuple, list)):
            return model_output[1]
        else:
            raise TypeError(f"Cannot extract features from {type(model_output)}")

    def _normalize(self, features: torch.Tensor) -> torch.Tensor:
        """L2 normalize embeddings in float32 for numerical stability."""
        features = features.float()
        return features / (features.norm(dim=-1, keepdim=True) + 1e-8)

    @staticmethod
    def _distance_to_score(distance: float) -> float:
        """Convert default squared-L2 distance for unit vectors to cosine."""
        return max(0.0, min(1.0, 1.0 - float(distance) / 2.0))

    @staticmethod
    def _hash_from_stat(image_path: str, stat: os.stat_result) -> str:
        content = f"{image_path}:{stat.st_size}:{stat.st_mtime}"
        return hashlib.md5(content.encode()).hexdigest()

    def _get_image_hash(self, image_path: str) -> str:
        """Generate a hash for an image file to detect changes."""
        try:
            return self._hash_from_stat(image_path, os.stat(image_path))
        except OSError:
            return hashlib.md5(image_path.encode()).hexdigest()

    @staticmethod
    def _scan_folder_files(
        root: Path,
        suffixes: set[str],
        advance=None,
    ) -> List[Tuple[str, Optional[os.stat_result]]]:
        """Recursively list matching files inside root using low-syscall os.scandir.

        Non-symlink files under an already-canonical root skip redundant resolve()
        and stat() syscalls (major speedup on Windows NTFS), while symlinks and
        junctions are still strictly resolved and checked for containment.
        """
        root_resolved = canonical_path(root)
        root_str = str(root_resolved)
        root_norm = os.path.normcase(root_str)
        visited_dirs = {root_norm}
        stack = [root_str]
        found: Dict[str, Optional[os.stat_result]] = {}

        while stack:
            current_dir = stack.pop()
            try:
                it = os.scandir(current_dir)
            except OSError:
                continue
            with it:
                for entry in it:
                    if advance is not None:
                        advance(1)
                    try:
                        is_link = entry.is_symlink() or (
                            hasattr(entry, "is_junction") and entry.is_junction()
                        )
                    except OSError:
                        continue
                    if is_link:
                        try:
                            resolved = canonical_path(entry.path)
                            resolved_str = str(resolved)
                            resolved_norm = os.path.normcase(resolved_str)
                            if os.path.commonpath([resolved_norm, root_norm]) != root_norm:
                                continue
                            if resolved.is_dir():
                                if resolved_norm not in visited_dirs:
                                    visited_dirs.add(resolved_norm)
                                    stack.append(resolved_str)
                            elif resolved.is_file():
                                _, link_ext = os.path.splitext(entry.name)
                                _, target_ext = os.path.splitext(resolved_str)
                                if link_ext.lower() in suffixes or target_ext.lower() in suffixes:
                                    found.setdefault(resolved_str, None)
                        except (OSError, ValueError, RuntimeError):
                            continue
                        continue

                    try:
                        if entry.is_dir(follow_symlinks=False):
                            dir_norm = os.path.normcase(entry.path)
                            if dir_norm not in visited_dirs:
                                visited_dirs.add(dir_norm)
                                stack.append(entry.path)
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                    except OSError:
                        continue

                    _, ext = os.path.splitext(entry.name)
                    if ext.lower() not in suffixes:
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        st = None
                    found[entry.path] = st

        return sorted(found.items(), key=lambda item: item[0])

    def get_image_version(self, image_path: str) -> str:
        """Return the lightweight version token used by caches and indexing."""
        return self._get_image_hash(image_path)

    @lru_cache(maxsize=32768)
    def _get_image_dimensions_cached(
        self, image_path: str, version: str
    ) -> Tuple[int, int]:
        """Read display dimensions once per file version without decoding pixels."""
        try:
            with Image.open(image_path) as image:
                width, height = image.size
                orientation = image.getexif().get(274, 1)
                if orientation in {5, 6, 7, 8}:
                    width, height = height, width
                return max(width, 1), max(height, 1)
        except Exception:
            return 4, 3

    def get_image_dimensions(
        self, image_path: str, version: Optional[str] = None
    ) -> Tuple[int, int]:
        """Return cached display dimensions for stable result layout."""
        return self._get_image_dimensions_cached(
            image_path, version or self.get_image_version(image_path)
        )

    def _get_indexed_images(self) -> Dict[str, str]:
        """Get map of already indexed image paths to their hashes."""
        try:
            result = self.collection.get(include=["metadatas"])
            if result and result["metadatas"]:
                return {
                    meta["path"]: meta.get("file_hash", "")
                    for meta in result["metadatas"]
                    if meta and "path" in meta
                }
        except Exception as e:
            print(f"Warning: Could not get indexed images: {e}")
        return {}

    def index_images(
        self,
        image_dir: Union[str, Path],
        extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".bmp"),
        batch_size: int = 16,
        resume: bool = True,
        include_media: bool = False,
        *,
        _lease=None,
    ) -> bool:
        """Refresh one registered folder; force refresh never clears other roots."""
        if batch_size < 1:
            raise ValueError("Batch size must be at least 1")
        from fern import terminal as term

        with self._mutation(_lease):
            # Preflight errors propagate before marking a run or writing vectors.
            root = canonical_path(image_dir)
            folder = self._register_folder(root, include_media)
            root = Path(folder["path"])
            # Owning the only writer proves any older running summary was abandoned.
            folders = self._folder_registry()
            interrupted = False
            for previous in folders:
                last_run = previous.get("last_run")
                if last_run and last_run.get("status") == "running":
                    previous["last_run"] = {**last_run, "status": "interrupted"}
                    interrupted = True
            if interrupted:
                self._save_folders(folders)
            run = {
                "status": "running", "started_at": datetime.now().isoformat(),
                "finished_at": None, "processed": 0, "skipped": 0, "failed": 0,
            }
            self._set_folder_run(folder["id"], run)
            self.is_indexing = True
            self.index_progress = {"current": 0, "total": 0, "status": "scanning"}
            elapsed = 0.0
            try:
                suffixes = {extension.lower() for extension in extensions}
                with term.scan_progress(root) as advance_scan:
                    scanned_entries = self._scan_folder_files(
                        root, suffixes, advance=advance_scan
                    )
                paths = [path for path, _ in scanned_entries]
                indexed = self._get_indexed_images() if resume else {}
                pending = []
                for path, entry_stat in scanned_entries:
                    existing_hash = indexed.get(path)
                    if existing_hash is not None:
                        current_hash = (
                            self._hash_from_stat(path, entry_stat)
                            if entry_stat is not None
                            else self._get_image_hash(path)
                        )
                        if existing_hash == current_hash:
                            run["skipped"] += 1
                            continue
                    pending.append(path)
                self.index_progress = {"current": 0, "total": len(pending), "status": "indexing"}
                self._set_folder_run(folder["id"], run)
                term.ok(
                    f"Found {len(paths):,} images ({run['skipped']:,} unchanged, {len(pending):,} to index)"
                )
                if not paths:
                    term.info("No still images found.")
                elif not pending:
                    term.info("All still images already indexed.")
                if pending:
                    upsert_chunk = max(batch_size, 128)
                    buf_ids: List[str] = []
                    buf_embeddings: List[List[float]] = []
                    buf_metadatas: List[dict] = []
                    last_run_sync = time.monotonic()

                    def flush_buffer(progress_ui, force_sync: bool = False) -> None:
                        nonlocal last_run_sync
                        if buf_ids:
                            try:
                                self.collection.upsert(
                                    ids=buf_ids,
                                    embeddings=buf_embeddings,
                                    metadatas=buf_metadatas,
                                )
                                self._changed()
                                run["processed"] += len(buf_ids)
                            except Exception as error:
                                run["failed"] += len(buf_ids)
                                progress_ui.log_error(f"Error processing batch: {error}")
                            finally:
                                buf_ids.clear()
                                buf_embeddings.clear()
                                buf_metadatas.clear()
                        now = time.monotonic()
                        if force_sync or (now - last_run_sync) >= 2.0:
                            self._set_folder_run(folder["id"], run)
                            last_run_sync = now

                    seen = 0
                    with term.indexing_progress(len(pending), desc="Indexing") as progress:
                        try:
                            for batch_count, valid_paths, valid_hashes, inputs, errors, proc_error in self._iter_prepared_batches(pending, batch_size):
                                for bad_path, error in errors:
                                    run["failed"] += 1
                                    progress.log_error(f"Cannot load {bad_path}: {error}")
                                if proc_error is not None:
                                    run["failed"] += len(valid_paths)
                                    progress.log_error(f"Error processing batch: {proc_error}")
                                elif inputs is not None and valid_paths:
                                    try:
                                        embeddings = self._encode_inputs(inputs)
                                        indexed_at = datetime.now().isoformat()
                                        buf_ids.extend(valid_paths)
                                        buf_embeddings.extend(embeddings)
                                        buf_metadatas.extend(
                                            {
                                                "path": path,
                                                "root_id": folder["id"],
                                                "file_hash": file_hash,
                                                "indexed_at": indexed_at,
                                            }
                                            for path, file_hash in zip(valid_paths, valid_hashes)
                                        )
                                        if len(buf_ids) >= upsert_chunk:
                                            flush_buffer(progress)
                                    except Exception as error:
                                        run["failed"] += len(valid_paths)
                                        progress.log_error(f"Error processing batch: {error}")
                                seen += batch_count
                                progress.advance(batch_count, failed=run["failed"])
                                self.index_progress["current"] = seen
                                if (time.monotonic() - last_run_sync) >= 2.0:
                                    self._set_folder_run(folder["id"], run)
                                    last_run_sync = time.monotonic()
                        finally:
                            flush_buffer(progress, force_sync=True)
                            elapsed = progress.elapsed
                if folder.get("include_media"):
                    self._index_media_units(root, folder, run, batch_size, resume)
                run["status"] = "completed_with_errors" if run["failed"] else "completed"
                run["finished_at"] = datetime.now().isoformat()
                self._set_folder_run(folder["id"], run)
                self._modify_metadata({
                    "last_indexed": run["finished_at"],
                    "total_images": self.collection.count(),
                })
                self.index_progress["status"] = run["status"]
                rate = (
                    f" ({run['processed'] / elapsed:,.1f} img/s)"
                    if run["processed"] and elapsed > 0
                    else ""
                )
                detail = f"{term.format_duration(elapsed)}{rate}" if elapsed > 0 else ""
                term.ok(
                    f"Indexing complete: {run['processed']} processed, "
                    f"{run['skipped']} skipped, {run['failed']} failed.",
                    detail,
                )
                return run["failed"] == 0
            except KeyboardInterrupt as exc:
                run["status"] = "interrupted"
                run["finished_at"] = datetime.now().isoformat()
                try:
                    self._set_folder_run(folder["id"], run)
                    self._modify_metadata({
                        "last_indexed": run["finished_at"],
                        "total_images": self.collection.count(),
                    })
                except Exception:
                    pass
                self.index_progress["status"] = "interrupted"
                saved = f"{run['processed']:,} processed saved · run again to resume"
                term.interrupted(f"Indexing interrupted · {saved}")
                exc._fern_reported = True
                raise
            except Exception as error:
                run.update(status="failed", error=str(error), finished_at=datetime.now().isoformat())
                self._set_folder_run(folder["id"], run)
                self.index_progress["status"] = "failed"
                term.err(f"Indexing error: {error}")
                return False
            finally:
                self.is_indexing = False

    @staticmethod
    def _asset_id(path: str) -> str:
        normalized = os.path.normcase(str(Path(path).expanduser().resolve()))
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]

    def _media_generation(self, file_hash: str) -> str:
        return hashlib.sha256(
            f"{file_hash}:{self.media_policy.fingerprint}".encode("ascii")
        ).hexdigest()[:16]

    def _target_image_size(self) -> int:
        """Infer target input resolution from any vision processor."""
        img_proc = getattr(self.processor, "image_processor", self.processor)
        candidates: List[int] = []
        for attr in ("crop_size", "size"):
            value = getattr(img_proc, attr, None)
            if isinstance(value, int) and value > 0:
                candidates.append(value)
            elif isinstance(value, dict):
                candidates.extend(
                    int(v) for v in value.values() if isinstance(v, (int, float)) and v > 0
                )
            elif isinstance(value, (tuple, list)):
                candidates.extend(
                    int(v) for v in value if isinstance(v, (int, float)) and v > 0
                )
        return max(candidates) if candidates else 384

    @staticmethod
    def _to_rgb(image: Image.Image, *, detach: bool = False) -> Image.Image:
        """Convert any PIL image to RGB cleanly without palette-transparency warnings."""
        if image.mode == "P" and "transparency" in image.info:
            rgba = image.convert("RGBA")
            try:
                return rgba.convert("RGB")
            finally:
                rgba.close()
        if image.mode != "RGB":
            return image.convert("RGB")
        return image.copy() if detach else image

    def _decode_image(
        self, path: str, draft_size: int
    ) -> Tuple[Optional[Image.Image], Optional[str], Optional[Exception]]:
        """Hash and decode one image with quality-preserving JPEG DCT draft scaling."""
        try:
            file_hash = self._get_image_hash(path)
            with Image.open(path) as source:
                if draft_size > 0 and source.format == "JPEG":
                    source.draft("RGB", (draft_size, draft_size))
                image = self._to_rgb(source, detach=True)
            return image, file_hash, None
        except Exception as error:
            return None, None, error

    def _pin_inputs(self, inputs: dict) -> dict:
        """Pin CPU tensors for async CUDA H2D transfers."""
        if self.device != "cuda":
            return inputs
        torch = _torch()
        return {
            key: value.pin_memory()
            if isinstance(value, torch.Tensor) and value.device.type == "cpu"
            else value
            for key, value in inputs.items()
        }

    def _iter_prepared_batches(self, pending: List[str], batch_size: int):
        """Decode images across worker threads and prefetch preprocessed tensor batches."""
        draft_size = self._target_image_size() * 2

        def prepare_chunk(batch_paths: List[str], pool: Optional[ThreadPoolExecutor]):
            if pool is not None and len(batch_paths) > 1:
                decoded = list(pool.map(lambda p: self._decode_image(p, draft_size), batch_paths))
            else:
                decoded = [self._decode_image(p, draft_size) for p in batch_paths]
            images: List[Image.Image] = []
            valid_paths: List[str] = []
            valid_hashes: List[str] = []
            errors: List[Tuple[str, Exception]] = []
            for path, (image, file_hash, error) in zip(batch_paths, decoded):
                if error is not None or image is None or file_hash is None:
                    errors.append((path, error or RuntimeError("Decode failed")))
                else:
                    images.append(image)
                    valid_paths.append(path)
                    valid_hashes.append(file_hash)
            inputs = None
            proc_error: Optional[Exception] = None
            try:
                if images:
                    inputs = self.processor(images=images, return_tensors="pt", padding=True)
                    inputs = self._pin_inputs(inputs)
            except Exception as error:
                proc_error = error
                inputs = None
            finally:
                for image in images:
                    image.close()
            return len(batch_paths), valid_paths, valid_hashes, inputs, errors, proc_error

        if len(pending) <= batch_size:
            workers = min(8, max(2, (os.cpu_count() or 4) // 2))
            if len(pending) > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    yield prepare_chunk(pending, pool)
            else:
                yield prepare_chunk(pending, None)
            return

        workers = min(8, max(2, (os.cpu_count() or 4) // 2))
        ready: "queue.Queue" = queue.Queue(maxsize=2)
        stop_event = threading.Event()
        sentinel = object()

        def enqueue(item) -> bool:
            while not stop_event.is_set():
                try:
                    ready.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def producer() -> None:
            try:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for start in range(0, len(pending), batch_size):
                        if stop_event.is_set():
                            break
                        chunk = pending[start : start + batch_size]
                        item = prepare_chunk(chunk, pool)
                        if not enqueue(item):
                            break
            finally:
                while True:
                    try:
                        ready.put(sentinel, timeout=0.1)
                        break
                    except queue.Full:
                        if stop_event.is_set():
                            try:
                                ready.get_nowait()
                            except queue.Empty:
                                pass

        thread = threading.Thread(target=producer, name="fern-prefetch", daemon=True)
        thread.start()
        try:
            while True:
                try:
                    item = ready.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is sentinel:
                    break
                yield item
        finally:
            stop_event.set()
            deadline = time.monotonic() + 1.0
            while thread.is_alive() and time.monotonic() < deadline:
                try:
                    ready.get_nowait()
                except queue.Empty:
                    thread.join(timeout=0.05)

    def _encode_inputs(self, inputs: dict) -> List[List[float]]:
        torch = _torch()
        moved = self._move_inputs(inputs)
        with torch.inference_mode():
            outputs = self.model.get_image_features(**moved)
            features = self._normalize(self._extract_tensor(outputs))
        return features.cpu().numpy().astype("float32").tolist()

    def _encode_images(
        self, images: List[Image.Image], batch_size: int
    ) -> List[List[float]]:
        embeddings: List[List[float]] = []
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt", padding=True)
            embeddings.extend(self._encode_inputs(inputs))
        return embeddings

    @staticmethod
    def _save_preview(image: Image.Image, destination: Path) -> None:
        """Atomically publish a generated JPEG preview."""
        handle = tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".jpg.tmp", delete=False
        )
        temporary = Path(handle.name)
        handle.close()
        try:
            image.save(temporary, format="JPEG", quality=82, optimize=True)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def index_media(
        self,
        media_dir: Union[str, Path],
        *,
        batch_size: int = 16,
        resume: bool = True,
        _lease=None,
    ) -> bool:
        """Refresh only GIF/video assets through the same folder writer."""
        return self.index_images(
            media_dir, extensions=(), batch_size=batch_size,
            resume=resume, include_media=True, _lease=_lease,
        )

    def _index_media_units(self, media_dir, folder, run, batch_size, resume) -> None:
        """Publish a complete frame generation before removing the old one."""
        extensions = {
            ".gif",
            ".mp4",
            ".m4v",
            ".mov",
            ".mpeg",
            ".mpg",
            ".webm",
            ".mkv",
            ".avi",
            ".wmv",
        }
        paths = [path for path, _ in self._scan_folder_files(media_dir, extensions)]
        if not paths:
            return

        indexed: Dict[str, Tuple[str, str]] = {}
        if resume:
            records = self.collection.get(where={"root_id": folder["id"]}, include=["metadatas"])
            by_path = {}
            for unit_id, meta in zip(
                records.get("ids") or [], records.get("metadatas") or []
            ):
                if meta and meta.get("path"):
                    by_path.setdefault(str(meta["path"]), []).append((unit_id, meta))
            for path in paths:
                file_hash = self._get_image_hash(path)
                generation = self._media_generation(file_hash)
                entries = by_path.get(path, [])
                current = [
                    entry
                    for entry in entries
                    if entry[1].get("generation") == generation
                ]
                expected_count = int(current[0][1].get("unit_count", 0)) if current else 0
                previews_ready = all(
                    entry[1].get("preview_path")
                    and Path(str(entry[1]["preview_path"])).is_file()
                    for entry in current
                )
                if not current or len(current) != expected_count or not previews_ready:
                    continue
                stale = [entry for entry in entries if entry not in current]
                try:
                    if stale:
                        self.collection.delete(ids=[unit_id for unit_id, _ in stale])
                        self._changed()
                    self._delete_previews([meta for _, meta in stale])
                except Exception as cleanup_error:
                    print(f"[WARN] Media cleanup retry failed for {path}: {cleanup_error}")
                    continue
                indexed[path] = (file_hash, self.media_policy.fingerprint)

        pending = [
            path
            for path in paths
            if indexed.get(path)
            != (self._get_image_hash(path), self.media_policy.fingerprint)
        ]
        run["skipped"] += len(paths) - len(pending)
        self._set_folder_run(folder["id"], run)
        if not pending:
            return

        media_offset = self.index_progress["current"]
        self.index_progress["total"] += len(pending)
        self.index_progress["status"] = "indexing media"
        preview_dir = Path(self.db_path).expanduser().resolve() / "media_previews"
        preview_dir.mkdir(parents=True, exist_ok=True)

        for index, path in enumerate(tqdm(pending, desc="Indexing media"), start=1):
            unit_batch = []
            new_previews: List[Path] = []
            old_previews = set()
            committed = False
            try:
                old = self.collection.get(where={"path": path}, include=["metadatas"])
                old_ids = set(old.get("ids") or [])
                old_previews = {
                    str(meta["preview_path"])
                    for meta in (old.get("metadatas") or [])
                    if meta and meta.get("preview_path")
                }

                file_hash = self._get_image_hash(path)
                asset_id = self._asset_id(path)
                generation = self._media_generation(file_hash)
                ids: List[str] = []
                embeddings: List[List[float]] = []
                metadatas = []

                def flush_units() -> None:
                    if not unit_batch:
                        return
                    try:
                        embeddings.extend(
                            self._encode_images(
                                [unit.image for unit in unit_batch],
                                batch_size=batch_size,
                            )
                        )
                        for unit in unit_batch:
                            unit_id = (
                                f"vu:{asset_id}:{generation}:{unit.ordinal:04d}"
                            )
                            preview = preview_dir / (
                                f"{hashlib.sha256(unit_id.encode()).hexdigest()}.jpg"
                            )
                            preview_image = unit.image.copy()
                            try:
                                preview_image.thumbnail(
                                    (640, 640), Image.Resampling.LANCZOS
                                )
                                self._save_preview(preview_image, preview)
                            finally:
                                preview_image.close()
                            new_previews.append(preview)
                            ids.append(unit_id)
                            metadata = {
                                "schema_version": 2,
                                "asset_id": asset_id,
                                "path": path,
                                "root_id": folder["id"],
                                "media_kind": (
                                    "gif"
                                    if Path(path).suffix.lower() == ".gif"
                                    else unit.media_kind.value
                                ),
                                "unit_index": unit.ordinal,
                                "timestamp_ms": round(
                                    unit.timestamp_seconds * 1000
                                ),
                                "width": unit.image.width,
                                "height": unit.image.height,
                                "file_hash": file_hash,
                                "generation": generation,
                                "policy_fingerprint": unit.policy_fingerprint,
                                "preview_path": str(preview),
                                "indexed_at": datetime.now().isoformat(),
                            }
                            if unit.duration_seconds is not None:
                                metadata["duration_ms"] = round(
                                    unit.duration_seconds * 1000
                                )
                            metadatas.append(metadata)
                    finally:
                        for unit in unit_batch:
                            unit.image.close()
                        unit_batch.clear()

                for unit in extract_visual_units(path, policy=self.media_policy):
                    unit_batch.append(unit)
                    if len(unit_batch) >= batch_size:
                        flush_units()
                flush_units()
                if not ids:
                    raise RuntimeError("media produced no visual units")
                for metadata in metadatas:
                    metadata["unit_count"] = len(ids)

                self.collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas)
                committed = True
                self._changed()
                try:
                    stale_ids = list(old_ids.difference(ids))
                    if stale_ids:
                        self.collection.delete(ids=stale_ids)
                        self._changed()
                    self._delete_previews([
                        meta for meta in old.get("metadatas") or []
                        if meta and str(meta.get("preview_path", "")) not in set(map(str, new_previews))
                    ])
                except Exception as cleanup_error:
                    tqdm.write(
                        f"[WARN] Media cleanup deferred for {path}: {cleanup_error}",
                        file=sys.stderr,
                    )
                run["processed"] += 1
            except Exception as error:
                run["failed"] += 1
                if not committed:
                    for preview in new_previews:
                        if str(preview) not in old_previews:
                            preview.unlink(missing_ok=True)
                tqdm.write(f"[WARN] Cannot index media {path}: {error}", file=sys.stderr)
            finally:
                for unit in unit_batch:
                    unit.image.close()
                self.index_progress["current"] = media_offset + index
                self._set_folder_run(folder["id"], run)

    def search_candidates(
        self, query: str, top_k: int = 5, root_id: Optional[str] = None
    ) -> List[SearchCandidate]:
        """Search visual units, collapse them to assets, then optionally rerank."""
        total_units, scope = self._search_scope(root_id)
        if total_units == 0:
            if root_id is not None:
                return []
            raise ValueError("No images indexed")
        if top_k < 1:
            return []

        try:
            torch = _torch()
            inputs = self.processor(text=[query], return_tensors="pt", padding=True)
            inputs = self._move_inputs(inputs)
            with torch.inference_mode():
                outputs = self.model.get_text_features(**inputs)
                features = self._normalize(self._extract_tensor(outputs))
                query_embedding = features.cpu().numpy().astype("float32")
        except Exception as error:
            raise RuntimeError(f"Failed to encode query: {error}") from error

        query_limit = min(total_units, max(top_k, 64))
        candidates: List[SearchCandidate] = []
        while True:
            try:
                results = self.collection.query(
                    query_embeddings=query_embedding.tolist(),
                    n_results=query_limit,
                    include=["metadatas", "distances"],
                    **scope,
                )
            except Exception as error:
                raise RuntimeError(f"Search failed: {error}") from error

            candidates = []
            seen_assets = set()
            ids = (results.get("ids") or [[]])[0]
            metadatas = (results.get("metadatas") or [[]])[0]
            distances = (results.get("distances") or [[]])[0]
            for unit_id, meta, distance in zip(ids, metadatas, distances):
                if not meta or "path" not in meta:
                    continue
                path = str(meta["path"])
                asset_id = str(meta.get("asset_id") or self._asset_id(path))
                if asset_id in seen_assets:
                    continue
                seen_assets.add(asset_id)
                media_kind = str(meta.get("media_kind", "image"))
                preview_value = meta.get("preview_path")
                preview = Path(str(preview_value)) if preview_value else None
                candidates.append(
                    SearchCandidate(
                        id=str(unit_id),
                        path=Path(path),
                        retrieval_score=self._distance_to_score(distance),
                        media_kind=media_kind,
                        timestamp_seconds=float(meta.get("timestamp_ms", 0)) / 1000,
                        contact_sheet_path=preview,
                        metadata={**meta, "asset_id": asset_id},
                    )
                )
                if len(candidates) >= top_k:
                    break
            if len(candidates) >= top_k or query_limit >= total_units:
                break
            query_limit = min(total_units, query_limit * 2)

        frames_by_asset = {}
        for meta in metadatas:
            if not meta or not meta.get("preview_path") or not meta.get("path"):
                continue
            asset_id = str(
                meta.get("asset_id") or self._asset_id(str(meta["path"]))
            )
            frames_by_asset.setdefault(asset_id, []).append(
                (int(meta.get("unit_index", 0)), Path(str(meta["preview_path"])))
            )
        candidates = [
            replace(
                candidate,
                frame_paths=tuple(
                    path
                    for _, path in sorted(
                        frames_by_asset.get(
                            str(candidate.metadata["asset_id"]), []
                        ),
                        key=lambda item: item[0],
                    )
                ),
            )
            if candidate.media_kind in {"gif", "video"}
            else candidate
            for candidate in candidates
        ]

        reranked = self.reranker.rerank(query, candidates[:top_k])
        ranked_candidates = []
        for final_rank, result in enumerate(reranked, start=1):
            metadata = {
                **result.candidate.metadata,
                "retrieval_rank": result.original_rank + 1,
                "final_rank": final_rank,
                "reranked": result.reranked,
            }
            if result.reranked:
                metadata["rerank_score"] = self._sigmoid(result.score)
            ranked_candidates.append(replace(result.candidate, metadata=metadata))
        return ranked_candidates

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    def search(
        self, query: str, top_k: int = 5, root_id: Optional[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Search images by text query.

        Args:
            query: Text query string
            top_k: Number of results to return

        Returns:
            List of (path, score) tuples
        """
        return [
            (
                str(candidate.path),
                float(
                    candidate.metadata.get(
                        "rerank_score", candidate.retrieval_score
                    )
                ),
            )
            for candidate in self.search_candidates(query, top_k, root_id=root_id)
        ]

    def search_by_image(
        self,
        image_path: Optional[str] = None,
        image_data: Optional[bytes] = None,
        top_k: int = 5,
        exclude_self: bool = True,
        root_id: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """
        Search images by image query (image-to-image search).

        Args:
            image_path: Path to query image (optional if image_data provided)
            image_data: Raw image bytes (optional if image_path provided)
            top_k: Number of results to return
            exclude_self: If True and image_path is in index, exclude it from results

        Returns:
            List of (path, score) tuples
        """
        total_units, scope = self._search_scope(root_id)
        if total_units == 0:
            if root_id is not None:
                return []
            raise ValueError("No images indexed")
        if top_k < 1:
            return []

        if image_path is None and image_data is None:
            raise ValueError("Either image_path or image_data must be provided")

        # Load and encode image
        try:
            if image_path:
                with Image.open(image_path) as source:
                    img = self._to_rgb(source, detach=True)
            else:
                with Image.open(BytesIO(image_data)) as source:
                    img = self._to_rgb(source, detach=True)

            torch = _torch()
            inputs = self.processor(images=[img], return_tensors="pt", padding=True)
            inputs = self._move_inputs(inputs)

            with torch.inference_mode():
                outputs = self.model.get_image_features(**inputs)
                img_features = self._extract_tensor(outputs)
                img_features = self._normalize(img_features)
                query_embedding = img_features.cpu().numpy().astype("float32")
        except Exception as e:
            raise RuntimeError(f"Failed to encode image: {e}")

        try:
            query_k = min(total_units, max(top_k, 64))
            paths_and_scores = []
            while True:
                results = self.collection.query(
                    query_embeddings=query_embedding.tolist(),
                    n_results=query_k,
                    include=["metadatas", "distances"],
                    **scope,
                )
                paths_and_scores = []
                seen_paths = set()
                if results["metadatas"] and results["distances"]:
                    for meta, distance in zip(
                        results["metadatas"][0], results["distances"][0]
                    ):
                        if not meta or "path" not in meta:
                            continue
                        path = str(meta["path"])
                        if path in seen_paths:
                            continue
                        seen_paths.add(path)
                        if exclude_self and image_path and path == image_path:
                            continue
                        paths_and_scores.append(
                            (path, self._distance_to_score(distance))
                        )
                        if len(paths_and_scores) >= top_k:
                            break
                if len(paths_and_scores) >= top_k or query_k >= total_units:
                    return paths_and_scores
                query_k = min(total_units, query_k * 2)
        except Exception as e:
            raise RuntimeError(f"Search failed: {e}")

    def find_duplicates(self, threshold: float = 0.97) -> List[Dict]:
        """
        Find duplicate or near-duplicate images.

        Args:
            threshold: Similarity threshold (0.0-1.0). Higher = stricter matching.

        Returns:
            List of duplicate groups
        """
        count = self.collection.count()
        if count < 2:
            return []

        print(f"Finding duplicates (threshold={threshold})...")

        # Get all embeddings
        result = self.collection.get(include=["embeddings", "metadatas"])

        if not result or not result["embeddings"]:
            return []

        stills = [
            (embedding, meta)
            for embedding, meta in zip(result["embeddings"], result["metadatas"])
            if meta
            and meta.get("media_kind", "image") == "image"
            and not meta.get("preview_path")
        ]
        if len(stills) < 2:
            return []
        embeddings = np.array([embedding for embedding, _ in stills], dtype="float32")
        paths = [str(meta["path"]) for _, meta in stills]

        # Compute pairwise similarities
        similarities = np.dot(embeddings, embeddings.T)

        # Find pairs above threshold (upper triangle only)
        rows, cols = np.where(np.triu(similarities >= threshold, k=1))

        if len(rows) == 0:
            print("No duplicates found")
            return []

        # Group into connected components using union-find
        parent = list(range(len(paths)))

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        for i, j in zip(rows, cols):
            union(int(i), int(j))

        # Group by root
        groups: Dict[int, List[int]] = {}
        for i in range(len(paths)):
            root = find(i)
            groups.setdefault(root, []).append(i)

        # Build result
        duplicate_groups = []
        for indices in groups.values():
            if len(indices) < 2:
                continue

            indices = sorted(indices)
            group_paths = [paths[i] for i in indices]
            group_scores = [
                float(similarities[i, j])
                for ii, i in enumerate(indices)
                for j in indices[ii + 1 :]
            ]

            duplicate_groups.append(
                {
                    "indices": indices,
                    "paths": group_paths,
                    "scores": group_scores,
                    "count": len(indices),
                    "representative": indices[0],
                    "avg_similarity": sum(group_scores) / len(group_scores)
                    if group_scores
                    else 1.0,
                }
            )

        duplicate_groups.sort(key=lambda x: (-x["count"], -x["avg_similarity"]))

        print(
            f"Found {len(duplicate_groups)} duplicate groups ({sum(g['count'] for g in duplicate_groups)} images)"
        )
        return duplicate_groups

    def _remove_image(self, path: str) -> bool:
        records = self.collection.get(where={"path": path}, include=["metadatas"])
        ids = records.get("ids") or []
        if not ids:
            return False
        self.collection.delete(ids=ids)
        self._changed()
        self._delete_previews(records.get("metadatas") or [])
        return True

    def remove_image(self, path: str, *, _lease=None) -> bool:
        """Remove an asset from the index, retaining its source file."""
        with self._mutation(_lease):
            try:
                return self._remove_image(path)
            except Exception as error:
                print(f"Warning: Could not remove {path}: {error}")
                return False

    def remove_images(self, paths: List[str], *, _lease=None) -> Tuple[int, List[str]]:
        """Remove index records under one lease, retaining all source files."""
        with self._mutation(_lease):
            failed = []
            for path in paths:
                try:
                    removed = self._remove_image(path)
                except Exception as error:
                    print(f"Warning: Could not remove {path}: {error}")
                    removed = False
                if not removed:
                    failed.append(path)
            return len(paths) - len(failed), failed

    def get_stats(self) -> Dict:
        """Get database statistics."""
        unit_count = self.collection.count()
        metadata = self._collection_metadata()
        revision = int(metadata.get("revision", 0))
        if getattr(self, "_asset_count_revision", None) != revision:
            self._asset_count_cache = None
        if self._asset_count_cache is None:
            records = self.collection.get(include=["metadatas"])
            self._asset_count_cache = len(
                {
                    str(meta["path"])
                    for meta in (records.get("metadatas") or [])
                    if meta and meta.get("path")
                }
            )
            self._asset_count_revision = revision

        return {
            "total_images": self._asset_count_cache,
            "total_visual_units": unit_count,
            "model_name": self.model_name,
            "collection_name": self.collection_name,
            "last_indexed": metadata.get("last_indexed"),
        }

    def clear_database(self, *, _lease=None) -> bool:
        """Clear this model's vectors while retaining its registered folders."""
        with self._mutation(_lease):
            try:
                records = self.collection.get(include=["metadatas"])
                ids = records.get("ids") or []
                if ids:
                    self.collection.delete(ids=ids)
                    self._changed()
                self._delete_previews(records.get("metadatas") or [])
                folders = self._folder_registry()
                for folder in folders:
                    folder["last_run"] = None
                self._modify_metadata({
                    "folders_json": json.dumps(folders, ensure_ascii=True),
                    "last_indexed": "", "total_images": 0,
                }, bump=True)
                self._asset_count_cache = None
                return True
            except Exception as error:
                print(f"Error clearing database: {error}")
                return False

    def get_image_base64(
        self, image_path: str, max_size: int = 320, quality: int = 85
    ) -> Optional[str]:
        """Convert image to base64 for web display."""
        try:
            with Image.open(image_path) as img:
                img = self._to_rgb(img)
                img.thumbnail((max_size, max_size))
                buffer = BytesIO()
                img.save(buffer, format="JPEG", quality=quality, optimize=True)
                return base64.b64encode(buffer.getvalue()).decode()
        except Exception as e:
            print(f"⚠ Failed to generate thumbnail for {image_path}: {e}")
            return None

    def get_thumbnail_path(
        self, image_path: str, max_size: int = 640, quality: int = 90
    ) -> Optional[Path]:
        """Return a cached JPEG thumbnail path, generating it when needed."""
        version = self._get_image_hash(image_path)
        cache_key = hashlib.sha256(
            f"{version}:{max_size}:{quality}:jpeg".encode()
        ).hexdigest()
        cache_dir = Path(self.db_path) / "thumbnails"
        cache_path = cache_dir / f"{cache_key}.jpg"

        if cache_path.is_file():
            return cache_path

        temp_path = cache_path.with_name(
            f"{cache_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source)
                image = self._to_rgb(image)
                image.thumbnail((max_size, max_size))
                image.save(temp_path, format="JPEG", quality=quality)
            os.replace(temp_path, cache_path)
            return cache_path
        except Exception as e:
            print(f"⚠ Failed to generate cached thumbnail for {image_path}: {e}")
            return None
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    def display_results(self, results: List[Tuple[str, float]]) -> None:
        """Display search results in terminal."""
        if not results:
            print("No results found")
            return

        print(f"\n{'=' * 70}")
        for i, (path, score) in enumerate(results, 1):
            print(f"{i}. {score:.4f} | {os.path.basename(path)}")

        # Try to display images
        try:
            import matplotlib.pyplot as plt

            n = len(results)
            fig, axes = plt.subplots(1, min(n, 5), figsize=(15, 3))
            if n == 1:
                axes = [axes]

            for idx, (path, score) in enumerate(results[:5]):
                try:
                    img = Image.open(path)
                    axes[idx].imshow(img)
                    axes[idx].set_title(f"{score:.3f}")
                    axes[idx].axis("off")
                except Exception:
                    pass
            plt.tight_layout()
            plt.show()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="Local Image Search with CLIP")
    parser.add_argument(
        "embed", nargs="?", help="Directory containing images to embed/index"
    )
    parser.add_argument("search", nargs="?", help="Text query to search for")
    parser.add_argument(
        "--model",
        "-m",
        default=DEFAULT_MODEL,
        help=f"HuggingFace model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=5,
        help="Number of search results (default: 5)",
    )
    parser.add_argument(
        "--reindex",
        "-r",
        action="store_true",
        help="Clear existing database before indexing",
    )
    parser.add_argument(
        "--list-models",
        "-l",
        action="store_true",
        help="List available models and exit",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help=f"ChromaDB path (FERN_DB_PATH overrides default: {CHROMA_DB_PATH})",
    )
    parser.add_argument(
        "--stats", action="store_true", help="Show database stats and exit"
    )

    args = parser.parse_args()

    if args.list_models:
        list_available_models()
        return

    # Show stats without loading model weights
    if args.stats:
        try:
            searcher = LocalImageSearch(
                model_name=args.model, db_path=args.db_path, defer_model=True
            )
        except Exception as e:
            print(f"[ERROR] Failed to open database: {e}")
            sys.exit(1)
        stats = searcher.get_stats()
        print("\nDatabase Stats:")
        print(f"  Collection: {stats['collection_name']}")
        print(f"  Model: {stats['model_name']}")
        print(f"  Total images: {stats['total_images']}")
        if stats["last_indexed"]:
            print(f"  Last indexed: {stats['last_indexed']}")
        return

    print(f"Loading model: {args.model}")

    try:
        searcher = LocalImageSearch(model_name=args.model, db_path=args.db_path)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        sys.exit(1)

    # Index images
    try:
        if args.embed:
            success = searcher.index_images(args.embed, resume=not args.reindex)
            if not success:
                sys.exit(1)

        # Check if we have any images
        if searcher.get_stats()["total_images"] == 0:
            print("No images indexed. Specify a folder to embed: fern <folder>")
            sys.exit(1)

        # Search
        if args.search:
            results = searcher.search(args.search, args.top_k)
            searcher.display_results(results)
        else:
            print("\nInteractive mode. Type queries (or 'quit' to exit):")
            while True:
                try:
                    query = input("\nQuery: ").strip()
                    if query.lower() in ["quit", "exit", "q"]:
                        break
                    if query:
                        results = searcher.search(query, args.top_k)
                        searcher.display_results(results)
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"Error: {e}")
    except KeyboardInterrupt as exc:
        if not getattr(exc, "_fern_reported", False):
            from fern import terminal as term

            term.interrupted("Interrupted.")
        sys.exit(130)


if __name__ == "__main__":
    main()

"""Folder behavior against an isolated real Chroma index and tiny fake encoder."""

import importlib
import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from fern.embed import LocalImageSearch
from fern.folders import DatabaseInUseError, MutationBusyError


class TinyEncoder:
    def __init__(self):
        self.image_count = 0

    def get_image_features(self, pixels):
        self.image_count += len(pixels)
        return pixels

    def get_text_features(self, pixels):
        return pixels


def tiny_processor(*, images=None, text=None, **kwargs):
    if text is not None:
        vectors = [[0, 0, 1, .05] if "blue" in value else [1, 0, 0, .05] for value in text]
    else:
        images = [images] if isinstance(images, Image.Image) else images
        vectors = [
            [*(np.asarray(image).mean(axis=(0, 1)) / 255).tolist(), .05]
            for image in images
        ]
    return {"pixels": torch.tensor(vectors, dtype=torch.float32)}


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    instance = LocalImageSearch(db_path=tmp_path / "database", defer_model=True)
    instance.processor = tiny_processor
    instance.model = TinyEncoder()
    instance.model_ready = True
    return instance


def write_image(path, color="red"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), color).save(path)
    return path.resolve()


def folder_for(engine, path):
    return next(folder for folder in engine.list_folders() if Path(folder["path"]) == path)


def test_folders_persist_and_resume_only_missing_or_changed_work(engine, tmp_path):
    root = tmp_path / "photos"
    first = write_image(root / "first.jpg")
    second = write_image(root / "nested" / "second.jpg", "blue")
    assert engine.index_images(root)
    folder = folder_for(engine, root)
    assert folder["count"] == 2
    assert folder["last_run"]["status"] == "completed"
    assert {item["path"] for item in folder["directories"]} >= {str(root), str(second.parent)}
    assert set(engine.collection.get(where={"root_id": folder["id"]})["ids"]) == {str(first), str(second)}

    encoded = engine.model.image_count
    assert engine.index_images(root)
    assert engine.model.image_count == encoded
    assert folder_for(engine, root)["last_run"]["skipped"] == 2

    write_image(first, "green")
    assert engine.index_images(root)
    assert engine.model.image_count == encoded + 1
    reopened = LocalImageSearch(db_path=engine.db_path, defer_model=True)
    saved = folder_for(reopened, root)
    assert saved["id"] == folder["id"]
    assert saved["count"] == 2
    assert saved["last_run"]["status"] == "completed"


def test_partial_failure_is_persisted_and_retried(engine, tmp_path):
    root = tmp_path / "partial"
    write_image(root / "good.jpg")
    bad = root / "bad.jpg"
    bad.write_text("not an image", encoding="utf-8")
    assert engine.index_images(root) is False
    folder = folder_for(engine, root)
    assert folder["count"] == 1
    assert folder["last_run"]["status"] == "completed_with_errors"
    assert folder["last_run"]["failed"] == 1

    encoded = engine.model.image_count
    write_image(bad, "blue")
    assert engine.index_images(root)
    assert engine.model.image_count == encoded + 1
    assert folder_for(engine, root)["count"] == 2


def test_default_index_output_reports_scan_progress_and_resume(engine, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("FERN_DEBUG", raising=False)
    root = tmp_path / "photos"
    write_image(root / "one.jpg")
    write_image(root / "two.jpg", "blue")
    assert engine.index_images(root, batch_size=1)
    output = capsys.readouterr()
    assert "Scanning " in output.out
    assert "Found 2 images" in output.out
    assert "Indexing" in output.err
    assert "2/2" in output.err
    assert "2 processed" in output.out
    assert "0 failed" in output.out

    assert engine.index_images(root, batch_size=1)
    output = capsys.readouterr()
    assert "2 unchanged" in output.out
    assert "2 skipped" in output.out
    assert "0 processed" in output.out


def test_progress_completes_failed_only_batches_and_reports_errors(engine, tmp_path, capsys):
    root = tmp_path / "broken"
    root.mkdir()
    (root / "bad.jpg").write_bytes(b"invalid image")
    assert engine.index_images(root, batch_size=1) is False
    output = capsys.readouterr()
    assert "Cannot load" in output.err
    assert "1/1" in output.err
    assert "0 processed" in output.out
    assert "1 failed" in output.out
    assert folder_for(engine, root)["last_run"]["status"] == "completed_with_errors"


def test_file_changed_during_inference_is_processed_on_next_refresh(engine, tmp_path):
    root = tmp_path / "photos"
    source = write_image(root / "one.jpg")
    original_version = engine.get_image_version(str(source))
    encode = engine.model.get_image_features
    changed = False

    def encode_then_change(pixels):
        nonlocal changed
        result = encode(pixels)
        if not changed:
            write_image(source, "blue")
            changed = True
        return result

    engine.model.get_image_features = encode_then_change
    assert engine.index_images(root)
    record = engine.collection.get(ids=[str(source)], include=["metadatas"])["metadatas"][0]
    assert record["file_hash"] == original_version
    assert record["file_hash"] != engine.get_image_version(str(source))
    assert engine.index_images(root)
    assert engine.model.image_count == 2


def test_keyboard_interrupt_flushes_progress_marks_interrupted_and_resumes(engine, tmp_path, capsys):
    root = tmp_path / "photos"
    write_image(root / "a.jpg", "red")
    write_image(root / "b.jpg", "green")
    write_image(root / "c.jpg", "blue")
    encode = engine.model.get_image_features
    calls = 0

    def interrupt_on_second(pixels):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt()
        return encode(pixels)

    engine.model.get_image_features = interrupt_on_second
    with pytest.raises(KeyboardInterrupt):
        engine.index_images(root, batch_size=1)

    folder = folder_for(engine, root)
    assert folder["count"] == 1
    assert folder["last_run"]["status"] == "interrupted"
    assert folder["last_run"]["processed"] == 1
    assert engine.is_indexing is False
    assert "interrupted" in capsys.readouterr().err.lower()

    # Resuming cleanly completes only the remaining 2 images.
    engine.model.get_image_features = encode
    assert engine.index_images(root, batch_size=1)
    folder = folder_for(engine, root)
    assert folder["count"] == 3
    assert folder["last_run"]["status"] == "completed"
    assert folder["last_run"]["skipped"] == 1
    assert folder["last_run"]["processed"] == 2


def test_root_search_rebuild_and_remove_preserve_other_folders_and_files(engine, tmp_path):
    red = tmp_path / "red"
    blue = tmp_path / "blue"
    red_file = write_image(red / "one.jpg")
    blue_file = write_image(blue / "two.jpg", "blue")
    assert engine.index_images(red)
    assert engine.index_images(blue)
    red_id = folder_for(engine, red)["id"]
    blue_id = folder_for(engine, blue)["id"]
    results = engine.search_candidates("red", 1, root_id=blue_id)
    assert [item.path for item in results] == [blue_file]
    results = engine.search_by_image(image_path=str(red_file), root_id=blue_id)
    assert [item[0] for item in results] == [str(blue_file)]

    encoded = engine.model.image_count
    assert engine.index_images(red, resume=False)
    assert engine.model.image_count == encoded + 1
    assert folder_for(engine, blue)["count"] == 1
    engine.remove_folder(red_id)
    assert [folder["id"] for folder in engine.list_folders()] == [blue_id]
    assert engine.collection.count() == 1
    assert red_file.is_file() and blue_file.is_file()


def test_invalid_and_overlapping_roots_leave_existing_library_unchanged(engine, tmp_path):
    root = tmp_path / "photos"
    write_image(root / "one.jpg")
    assert engine.index_images(root)
    original = engine.collection.get(include=["metadatas"])
    with pytest.raises(ValueError):
        engine.index_images(root / "missing", resume=False)
    child = root / "child"
    child.mkdir()
    with pytest.raises(ValueError):
        engine.register_folder(child)
    with pytest.raises(ValueError):
        engine.register_folder(tmp_path)
    assert engine.collection.get(include=["metadatas"]) == original
    assert len(engine.list_folders()) == 1


def test_mutation_reservation_blocks_other_threads_and_clients(engine):
    lease = engine.acquire_mutation()
    contender = LocalImageSearch(db_path=engine.db_path, defer_model=True)
    with pytest.raises(MutationBusyError):
        contender.acquire_mutation()
    errors = []

    def compete():
        try:
            engine.acquire_mutation()
        except MutationBusyError:
            errors.append("busy")

    thread = threading.Thread(target=compete)
    thread.start()
    thread.join(3)
    assert errors == ["busy"]

    # Reservation is intentionally transferable to the HTTP indexing worker.
    thread = threading.Thread(target=lambda: engine.release_mutation(lease))
    thread.start()
    thread.join(3)
    second = contender.acquire_mutation()
    contender.release_mutation(second)


def test_writer_lock_blocks_an_independent_process(engine):
    import fern.folders

    script = """
import importlib.util
import sys
spec = importlib.util.spec_from_file_location('folder_lock_test', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    lease = module.acquire_writer(sys.argv[2])
except module.MutationBusyError:
    sys.exit(0)
lease.release()
sys.exit(1)
"""
    lease = engine.acquire_mutation()
    try:
        process = subprocess.run(
            [sys.executable, "-c", script, fern.folders.__file__, engine.db_path],
            capture_output=True, text=True, timeout=15,
        )
        assert process.returncode == 0, process.stderr
    finally:
        engine.release_mutation(lease)


def test_embedded_database_has_one_process_owner(engine):
    import fern.folders

    # Reopening through another client in this same process remains supported.
    fern.folders.claim_database(engine.db_path)
    script = """
import importlib.util
import sys
spec = importlib.util.spec_from_file_location('database_owner_test', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    module.claim_database(sys.argv[2])
except module.DatabaseInUseError as error:
    print(str(error))
    sys.exit(0)
sys.exit(1)
"""
    process = subprocess.run(
        [sys.executable, "-c", script, fern.folders.__file__, engine.db_path],
        capture_output=True, text=True, timeout=15,
    )
    assert process.returncode == 0, process.stderr
    assert "already open in another Fern process" in process.stdout


def test_owner_guard_runs_before_chroma_is_opened(monkeypatch, tmp_path):
    import fern.embed

    def owned_elsewhere(path):
        raise DatabaseInUseError("owned elsewhere")

    monkeypatch.setattr(fern.embed, "claim_database", owned_elsewhere)
    monkeypatch.setattr(
        fern.embed.chromadb, "PersistentClient",
        lambda **kwargs: pytest.fail("Blocked processes must not initialize Chroma"),
    )
    with pytest.raises(DatabaseInUseError, match="owned elsewhere"):
        LocalImageSearch(db_path=tmp_path / "blocked", defer_model=True)


def test_other_client_writes_refresh_counts_and_last_run(engine, tmp_path):
    assert engine.get_stats()["total_images"] == 0
    other = LocalImageSearch(db_path=engine.db_path, defer_model=True)
    other.processor, other.model = tiny_processor, TinyEncoder()
    root = tmp_path / "external"
    write_image(root / "one.jpg")
    assert other.index_images(root)
    assert engine.get_stats()["total_images"] == 1
    assert engine.get_stats()["last_indexed"]
    assert folder_for(engine, root)["count"] == 1


def test_interrupted_summary_survives_restart_and_refresh_skips_saved_work(engine, tmp_path):
    root = tmp_path / "photos"
    write_image(root / "one.jpg")
    assert engine.index_images(root)
    metadata = dict(engine.collection.metadata)
    folders = json.loads(metadata["folders_json"])
    folders[0]["last_run"]["status"] = "running"
    folders[0]["last_run"]["finished_at"] = None
    metadata["folders_json"] = json.dumps(folders)
    engine.collection.modify(metadata=metadata)
    reopened = LocalImageSearch(db_path=engine.db_path, defer_model=True)
    assert folder_for(reopened, root)["last_run"]["status"] == "interrupted"
    lease = engine.acquire_mutation()
    try:
        assert folder_for(reopened, root)["last_run"]["status"] == "running"
    finally:
        engine.release_mutation(lease)
    encoded = engine.model.image_count
    assert engine.index_images(root)
    assert engine.model.image_count == encoded
    assert folder_for(engine, root)["last_run"]["status"] == "completed"


def test_legacy_records_are_adopted_without_reembedding(engine, tmp_path):
    root = tmp_path / "photos"
    image = write_image(root / "one.jpg")
    engine.collection.upsert(
        ids=[str(image)], embeddings=[[1, 0, 0, .05]],
        metadatas=[{"path": str(image), "file_hash": engine.get_image_version(str(image))}],
    )
    folder = engine.register_folder(root)
    assert folder["count"] == 1
    assert engine.collection.get(where={"root_id": folder["id"]})["ids"] == [str(image)]
    assert engine.index_images(root)
    assert engine.model.image_count == 0


def test_gif_frames_share_root_resume_and_preserve_old_generation_on_failure(engine, tmp_path):
    root = tmp_path / "animated"
    root.mkdir()
    gif = root / "story.gif"
    frames = [Image.new("RGB", (12, 12), color) for color in ("red", "blue")]
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=200, loop=0)
    for frame in frames:
        frame.close()
    assert engine.index_images(root, include_media=True)
    folder = folder_for(engine, root)
    assert folder["count"] == 1
    before = engine.collection.get(where={"root_id": folder["id"]}, include=["metadatas"])
    assert before["ids"]
    previews = [Path(metadata["preview_path"]) for metadata in before["metadatas"]]
    assert all(path.is_file() for path in previews)
    encoded = engine.model.image_count
    # Omitting --media on a later refresh retains the saved folder policy.
    assert engine.index_images(root)
    assert engine.model.image_count == encoded

    def fail_encode(pixels):
        raise RuntimeError("fake inference failure")

    engine.model.get_image_features = fail_encode
    assert engine.index_images(root, resume=False) is False
    assert engine.collection.get(where={"root_id": folder["id"]}, include=["metadatas"]) == before
    assert all(path.is_file() for path in previews)
    assert gif.is_file()
    assert folder_for(engine, root)["last_run"]["status"] == "completed_with_errors"


def test_folder_atlas_uses_global_coordinates_and_rejects_escape(engine, tmp_path, monkeypatch):
    import fern.server

    server = importlib.reload(fern.server)
    root = tmp_path / "photos"
    other = tmp_path / "other"
    write_image(root / "one.jpg")
    nested = write_image(root / "nested" / "two.jpg", "green")
    write_image(other / "three.jpg", "blue")
    assert engine.index_images(root)
    assert engine.index_images(other)
    root_id = folder_for(engine, root)["id"]
    monkeypatch.setattr(server, "searcher", engine)
    with TestClient(server.app) as client:
        all_points = client.get("/api/atlas").json()["points"]
        response = client.get("/api/atlas", params={"root_id": root_id, "directory": str(nested.parent)})
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        expected_global = next(point for point in all_points if point["path"] == str(nested))
        assert data["points"] == [{**expected_global, "neighbors": []}]
        assert sum(cluster["count"] for cluster in data["clusters"]) == 1
        assert client.get("/api/atlas", params={"root_id": root_id, "directory": str(other)}).status_code == 400
        assert client.get("/api/atlas", params={"root_id": "unknown"}).status_code == 404
        assert len(client.get("/folders").json()["folders"]) == 2
        results = client.post("/search", json={"query": "red", "top_k": 1, "root_id": root_id})
        assert results.status_code == 200
        result = results.json()["results"][0]
        global_point = next(point for point in all_points if point["path"] == result["path"])
        assert result["position"] == global_point["position"]
        assert result["cluster"] == global_point["cluster"]


def test_atlas_waits_for_writer_and_can_serve_last_consistent_map(engine, tmp_path, monkeypatch):
    import fern.server

    server = importlib.reload(fern.server)
    root = tmp_path / "photos"
    write_image(root / "one.jpg")
    assert engine.index_images(root)
    monkeypatch.setattr(server, "searcher", engine)
    with TestClient(server.app) as client:
        lease = engine.acquire_mutation()
        try:
            waiting = client.get("/api/atlas")
            assert waiting.status_code == 503
            assert waiting.headers["retry-after"] == "2"
            assert "indexing" in waiting.json()["detail"]
        finally:
            engine.release_mutation(lease)
        complete = client.get("/api/atlas").json()
        lease = engine.acquire_mutation()
        try:
            other = tmp_path / "other"
            other.mkdir()
            engine.register_folder(other, _lease=lease)
            # The cached map is older than this registry revision, but coherent.
            cached = client.get("/api/atlas")
            assert cached.status_code == 200
            assert cached.json()["points"] == complete["points"]
        finally:
            engine.release_mutation(lease)


def test_atlas_reserves_vector_pages_and_releases_before_pca(engine, tmp_path, monkeypatch):
    import fern.server

    server = importlib.reload(fern.server)
    root = tmp_path / "photos"
    for index, color in enumerate(("red", "green", "blue")):
        write_image(root / f"{index}.jpg", color)
    assert engine.index_images(root)
    monkeypatch.setattr(server, "searcher", engine)
    collection_type = type(engine.collection)
    original_get = collection_type.get
    original_fit = server._fit_cosine_clusters
    reads = []

    def guarded_get(collection, *args, **kwargs):
        if "embeddings" in (kwargs.get("include") or []):
            with pytest.raises(MutationBusyError):
                engine.acquire_mutation()
            reads.append(True)
        return original_get(collection, *args, **kwargs)

    def fit_after_release(*args, **kwargs):
        lease = engine.acquire_mutation()
        engine.release_mutation(lease)
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(collection_type, "get", guarded_get)
    monkeypatch.setattr(server, "_fit_cosine_clusters", fit_after_release)
    assert len(server._atlas_points()) == 3
    assert reads


def test_same_count_writes_invalidate_atlas_and_clear_preserves_registry(engine, tmp_path, monkeypatch):
    import fern.server

    server = importlib.reload(fern.server)
    root = tmp_path / "photos"
    first = write_image(root / "one.jpg")
    write_image(root / "two.jpg", "green")
    write_image(root / "three.jpg", "blue")
    assert engine.index_images(root)
    monkeypatch.setattr(server, "searcher", engine)
    server._atlas_points()
    old_key = server.atlas_cache["key"]
    old_count = engine.collection.count()
    write_image(first, "blue")
    assert engine.index_images(root)
    server._atlas_points()
    assert engine.collection.count() == old_count
    assert server.atlas_cache["key"] != old_key
    roots = [folder["id"] for folder in engine.list_folders()]
    assert engine.clear_database()
    assert engine.collection.count() == 0
    assert [folder["id"] for folder in engine.list_folders()] == roots

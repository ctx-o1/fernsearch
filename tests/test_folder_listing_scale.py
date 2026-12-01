"""Folder discovery must scale with index metadata, not disk path lookups."""

import json
from pathlib import Path
from types import SimpleNamespace

from fern.embed import LocalImageSearch
from fern.folders import folder_id, stored_path_in_folder


def metadata_library(tmp_path, count=22396):
    root = tmp_path / "photos"
    root.mkdir()
    identity = folder_id(root)
    entries = [{"id": identity, "path": str(root), "include_media": False, "last_run": None}]
    metadata = {"revision": 1, "folders_json": json.dumps(entries)}
    records = [
        {"root_id": identity, "path": str(root / f"album-{index % 8}" / f"photo-{index}.jpg")}
        for index in range(count)
    ]
    # Multiple visual units of one asset must not inflate the folder count.
    records.extend([dict(records[0]), dict(records[0])])
    reads = []

    def read_records(**kwargs):
        reads.append(kwargs)
        return {"metadatas": records}

    library = LocalImageSearch.__new__(LocalImageSearch)
    library.db_path = str(tmp_path / "database")
    library.collection = SimpleNamespace(
        metadata=metadata, get=read_records, count=lambda: len(records),
    )
    return library, root, entries, metadata, records, reads


def test_large_folder_list_avoids_resolving_each_indexed_file(tmp_path, monkeypatch):
    library, root, _, _, _, reads = metadata_library(tmp_path)
    original_resolve = Path.resolve
    resolutions = []

    def track_resolution(path, *args, **kwargs):
        assert not path.name.startswith("photo-"), "Stored asset paths must not be resolved on disk"
        resolutions.append(str(path))
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", track_resolution)
    result = library.list_folders()
    assert len(result) == 1
    assert result[0]["count"] == 22396
    counts = {item["path"]: item["count"] for item in result[0]["directories"]}
    assert counts[str(root)] == 22396
    assert len(counts) == 9
    assert sum(count for directory, count in counts.items() if directory != str(root)) == 22396
    assert len(resolutions) < 20
    assert len(reads) == 1


def test_directory_cache_tracks_revision_but_run_summary_stays_fresh(tmp_path):
    library, root, entries, metadata, records, reads = metadata_library(tmp_path, 100)
    assert library.list_folders()[0]["count"] == 100
    entries[0]["last_run"] = {"status": "running", "processed": 5}
    metadata["folders_json"] = json.dumps(entries)
    second = library.list_folders()[0]
    assert second["last_run"]["processed"] == 5
    assert len(reads) == 1

    records.append({"root_id": entries[0]["id"], "path": str(root / "new" / "added.jpg")})
    metadata["revision"] += 1
    third = library.list_folders()[0]
    assert third["count"] == 101
    assert {item["path"]: item["count"] for item in third["directories"]}[str(root / "new")] == 1
    assert len(reads) == 2


def test_folder_lookup_does_not_enumerate_indexed_assets(tmp_path):
    library, root, entries, _, _, reads = metadata_library(tmp_path, 100)
    folder = library.get_folder(entries[0]["id"])
    assert folder["path"] == str(root)
    assert reads == []


def test_stored_path_containment_uses_components_without_filesystem_resolution(tmp_path, monkeypatch):
    root = tmp_path / "photos"

    def unexpected_resolution(*args, **kwargs):
        raise AssertionError("Trusted indexed path containment must stay lexical")

    monkeypatch.setattr(Path, "resolve", unexpected_resolution)
    assert stored_path_in_folder(root / "nested" / "one.jpg", root)
    assert not stored_path_in_folder(tmp_path / "photos-other" / "one.jpg", root)
    assert not stored_path_in_folder(Path("relative") / "one.jpg", root)

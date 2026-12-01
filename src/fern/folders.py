"""Folder identities, safe containment, and transferable database writer leases."""

import hashlib
import os
import threading
from pathlib import Path

from filelock import FileLock, Timeout


class MutationBusyError(RuntimeError):
    """Another Fern operation already owns this database's writer lease."""


class DatabaseInUseError(RuntimeError):
    """Another process owns the embedded Chroma runtime for this database."""


def canonical_path(path: str | os.PathLike[str]) -> Path:
    if os.fspath(path) == "":
        raise ValueError("Folder path must not be empty")
    return Path(path).expanduser().resolve()


def path_in_folder(path: str | os.PathLike[str], folder: str | os.PathLike[str]) -> bool:
    """Compare resolved paths by components, including Windows case folding."""
    try:
        candidate = os.path.normcase(str(canonical_path(path)))
        root = os.path.normcase(str(canonical_path(folder)))
        return os.path.commonpath([candidate, root]) == root
    except (ValueError, OSError, RuntimeError):
        return False


def stored_path_in_folder(
    path: str | os.PathLike[str], folder: str | os.PathLike[str]
) -> bool:
    """Compare persisted absolute paths without accessing the filesystem.

    Indexing has already resolved these paths. This is for catalog summaries,
    not for validating user input or authorizing filesystem access.
    """
    try:
        candidate = os.path.normcase(os.path.normpath(os.fspath(path)))
        root = os.path.normcase(os.path.normpath(os.fspath(folder)))
        if not os.path.isabs(candidate) or not os.path.isabs(root):
            return False
        return os.path.commonpath([candidate, root]) == root
    except (TypeError, ValueError, OSError):
        return False


def folder_id(path: str | os.PathLike[str]) -> str:
    normalized = os.path.normcase(str(canonical_path(path)))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


_writers_guard = threading.Lock()
_writers: dict[str, threading.Lock] = {}
_process_owners_guard = threading.Lock()
# Keep these locks alive for the process lifetime. Chroma's embedded runtime
# caches vector segments and has no public client-close/reopen operation.
_process_owners: dict[str, FileLock] = {}


def claim_database(db_path: str | os.PathLike[str]) -> None:
    """Allow one process, with any number of threads/clients, per local index."""
    directory = canonical_path(db_path)
    key = os.path.normcase(str(directory))
    with _process_owners_guard:
        if key in _process_owners:
            return
        directory.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(directory / ".fern-process.lock"), thread_local=False)
        try:
            lock.acquire(timeout=0)
        except Timeout as error:
            raise DatabaseInUseError(
                f"Database is already open in another Fern process: {directory}. "
                "If fern serve is running, use its Library actions to index folders, "
                "or stop the server before using the CLI with this database."
            ) from error
        _process_owners[key] = lock


def _writer(db_path: str | os.PathLike[str]) -> tuple[Path, threading.Lock]:
    directory = canonical_path(db_path)
    key = os.path.normcase(str(directory))
    with _writers_guard:
        lock = _writers.setdefault(key, threading.Lock())
    return directory, lock


class MutationLease:
    """A reserved writer which may be handed from a request to its worker."""

    def __init__(self, directory: Path, thread_lock: threading.Lock, file_lock: FileLock):
        self.directory = directory
        self._thread_lock = thread_lock
        self._file_lock = file_lock
        self._state = threading.Lock()
        self._active = True
        self._in_use = False

    def begin(self, db_path: str | os.PathLike[str]) -> None:
        with self._state:
            if not self._active or folder_id(db_path) != folder_id(self.directory):
                raise ValueError("Writer lease is inactive or belongs to another database")
            if self._in_use:
                raise MutationBusyError("This writer lease is already in use")
            self._in_use = True

    def end(self) -> None:
        with self._state:
            self._in_use = False

    def release(self) -> None:
        with self._state:
            if not self._active:
                return
            if self._in_use:
                raise MutationBusyError("Cannot release a writer while an operation is running")
            self._file_lock.release()
            self._active = False
            self._thread_lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()


def acquire_writer(db_path: str | os.PathLike[str]) -> MutationLease:
    directory, thread_lock = _writer(db_path)
    if not thread_lock.acquire(blocking=False):
        raise MutationBusyError("Another indexing or library operation is already running")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        file_lock = FileLock(str(directory / ".fern-write.lock"), thread_local=False)
        try:
            file_lock.acquire(timeout=0)
        except Timeout as error:
            raise MutationBusyError(
                "Another Fern process is changing this database"
            ) from error
        return MutationLease(directory, thread_lock, file_lock)
    except BaseException:
        thread_lock.release()
        raise


def writer_busy(db_path: str | os.PathLike[str]) -> bool:
    """Probe ownership without changing collection state or creating storage."""
    directory, thread_lock = _writer(db_path)
    if thread_lock.locked():
        return True
    lock_path = directory / ".fern-write.lock"
    if not lock_path.exists():
        return False
    file_lock = FileLock(str(lock_path), thread_local=False)
    try:
        file_lock.acquire(timeout=0)
    except Timeout:
        return True
    else:
        file_lock.release()
        return False

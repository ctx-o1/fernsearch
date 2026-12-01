"""Shared storage locations for Fern's command-line and web interfaces."""

import os
from pathlib import Path

from platformdirs import user_data_path


def default_db_path() -> Path:
    """Return the platform's per-user database location without creating it."""
    return user_data_path("fernsearch", appauthor=False) / "chromadb"


def resolve_db_path(db_path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve an explicit path, environment override, or per-user default."""
    if db_path is not None and os.fspath(db_path) == "":
        raise ValueError("Database path must not be empty")
    selected = (
        db_path
        if db_path is not None
        else os.environ.get("FERN_DB_PATH") or default_db_path()
    )
    return Path(selected).expanduser().resolve()

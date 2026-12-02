"""Fern - AI-powered local image search with CLIP."""

from fern.diagnostics import configure_library_output


configure_library_output()

__version__ = "1.0.0"
__all__ = ["LocalImageSearch", "AVAILABLE_MODELS", "DEFAULT_MODEL"]

from fern.models import AVAILABLE_MODELS, DEFAULT_MODEL  # noqa: E402


def __getattr__(name: str):
    if name == "LocalImageSearch":
        from fern.embed import LocalImageSearch

        return LocalImageSearch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""CLI entry point for Fern."""

import argparse
import sys

from fern.diagnostics import debug_enabled
from fern.models import DEFAULT_MODEL, list_available_models
from fern.paths import default_db_path, resolve_db_path
from fern.reranker import DEFAULT_MODEL as DEFAULT_RERANKER_MODEL
from fern.reranker import Qwen3VLReranker


CHROMA_DB_PATH = str(default_db_path())

# Lazily populated so lightweight commands (--help, --list-models, serve handoff)
# never import ChromaDB, PyTorch, or Transformers up front. Tests may monkeypatch
# this attribute directly.
LocalImageSearch = None


def _engine_class():
    if LocalImageSearch is not None:
        return LocalImageSearch
    from fern.embed import LocalImageSearch as _Engine

    return _Engine


def _reranker(args):
    model = getattr(args, "reranker", None)
    if not model:
        return None
    return Qwen3VLReranker(
        model_name=model,
        max_candidates=args.rerank_limit,
        failure_policy="passthrough",
    )


def cmd_embed(args):
    """Embed/index images from a directory."""
    import time
    import torch
    from fern import terminal as term

    if not args.folder:
        term.err("Folder path required")
        term.info("Usage: fern embed <folder> [options]")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if debug_enabled():
        term.info(f"Using device: {device}")
        if device == "cpu":
            term.warn("Running on CPU — consider CUDA-enabled PyTorch for GPU acceleration.")

    t0 = time.monotonic()
    try:
        with term.status(f"Loading model: {args.model} ({device.upper()})"):
            searcher = _engine_class()(
                model_name=args.model, db_path=args.db_path
            )
    except Exception as e:
        term.err(f"Failed to load model: {e}")
        sys.exit(1)
    term.ok(f"Loaded {args.model}", f"{device.upper()} · {term.format_duration(time.monotonic() - t0)}")

    # Index images with specified batch size
    try:
        success = searcher.index_images(
            args.folder,
            resume=not args.reindex,
            batch_size=args.batch,
            include_media=args.media,
        )
    except (ValueError, RuntimeError, OSError) as error:
        term.err(str(error))
        sys.exit(1)
    if not success:
        sys.exit(1)

    term.ok("Done", f"collection {searcher.collection_name}")


def cmd_search(args):
    """Search for images using text query."""
    from fern import terminal as term

    if not args.query:
        term.err("Search query required")
        term.info("Usage: fern search <query> [options]")
        sys.exit(1)

    try:
        with term.status("Opening library..."):
            searcher = _engine_class()(
                model_name=args.model,
                db_path=args.db_path,
                reranker=_reranker(args),
                defer_model=True,
            )
    except Exception as e:
        term.err(f"Failed to open database: {e}")
        sys.exit(1)

    # Check if we have any images before loading model weights
    stats = searcher.get_stats()
    if stats["total_images"] == 0:
        term.warn(f"No images indexed for model: {args.model}")
        term.info(f"Run: fern embed <folder> --model {args.model}")
        sys.exit(1)

    try:
        if hasattr(searcher, "ensure_model"):
            with term.status(f"Loading model: {args.model}"):
                searcher.ensure_model()
    except Exception as e:
        term.err(f"Failed to load model: {e}")
        sys.exit(1)

    # Search
    query = " ".join(args.query) if isinstance(args.query, list) else args.query

    try:
        scope = {"root_id": args.root_id} if args.root_id else {}
        with term.status(f'Searching "{query}"...'):
            results = searcher.search(query, args.top_k, **scope)
        term.print_search_results(
            query,
            str(stats.get("collection_name", "—")),
            int(stats.get("total_images", 0)),
            results,
        )
    except Exception as e:
        term.err(f"Search failed: {e}")
        sys.exit(1)


def cmd_stats(args):
    """Show database statistics without loading model weights."""
    from fern import terminal as term

    try:
        with term.status("Reading library stats..."):
            searcher = _engine_class()(
                model_name=args.model, db_path=args.db_path, defer_model=True
            )
            stats = searcher.get_stats()
    except Exception as e:
        term.err(f"Failed to open database: {e}")
        sys.exit(1)

    term.heading("fern", "stats")
    rows = [
        ("Collection", str(stats["collection_name"])),
        ("Model", str(stats["model_name"])),
        ("Total images", f"{int(stats['total_images']):,}"),
    ]
    if stats.get("last_indexed"):
        rows.append(("Last indexed", str(stats["last_indexed"])))
    term.kv(rows)


def cmd_folders(args):
    """Manage saved recursive roots in the selected model's library."""
    import time
    from fern import terminal as term

    action = args.folder_action or "list"
    try:
        if action == "list":
            with term.status("Loading saved folders..."):
                searcher = _engine_class()(
                    model_name=args.model,
                    db_path=args.db_path,
                    defer_model=True,
                )
                folders = searcher.list_folders()
            term.print_folders(args.db_path, args.model, folders)
            return
        if action == "remove":
            with term.status("Removing folder from index..."):
                searcher = _engine_class()(
                    model_name=args.model,
                    db_path=args.db_path,
                    defer_model=True,
                )
                searcher.remove_folder(args.root_id)
            term.ok("Folder removed from the index", "source files kept")
            return
        t0 = time.monotonic()
        with term.status(f"Loading model: {args.model}"):
            searcher = _engine_class()(
                model_name=args.model,
                db_path=args.db_path,
                defer_model=False,
            )
        term.ok(f"Loaded {args.model}", term.format_duration(time.monotonic() - t0))
        folder = searcher.get_folder(args.root_id)
        success = searcher.index_images(
            folder["path"],
            resume=action != "rebuild",
            include_media=folder.get("include_media", False),
        )
        if not success:
            sys.exit(1)
    except (ValueError, RuntimeError, OSError) as error:
        term.err(str(error))
        sys.exit(1)


def cmd_serve(args):
    """Launch the web UI."""
    from fern.server import main as web_main
    
    # Pass args to server
    import sys
    sys.argv = [sys.argv[0]]  # Reset argv
    if args.debug:
        sys.argv.append("--debug")
    if args.model != DEFAULT_MODEL:
        sys.argv.extend(["--model", args.model])
    sys.argv.extend(["--db-path", str(resolve_db_path(args.db_path))])
    if args.port != 5000:
        sys.argv.extend(["--port", str(args.port)])
    if args.host != "127.0.0.1":
        sys.argv.extend(["--host", args.host])
    if args.reranker:
        sys.argv.extend(["--reranker", args.reranker])
        sys.argv.extend(["--rerank-limit", str(args.rerank_limit)])
    folder = getattr(args, "folder", None) or getattr(args, "folder_flag", None)
    if folder:
        sys.argv.extend(["--folder", folder])
    
    web_main()


def main():
    """Main entry point with subcommands."""
    parser = argparse.ArgumentParser(
        description="Fern - AI-powered local image search with CLIP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  fern embed /path/to/images              # Index images
  fern embed /path/to/images --reindex    # Force reindex
  fern embed /path/to/images --batch 32   # Larger batch size
  fern search "red car"                   # Search images
  fern search sunset --top-k 20           # Search with more results
  fern stats                              # Show database stats
  fern folders                            # List saved folders
  fern folders refresh <id>               # Resume or update a folder
  fern serve                              # Open web UI
  fern serve /path/to/images              # Serve only one indexed folder
  fern serve --folder <id>                # Serve only one saved folder ID
  fern serve --port 8080                  # UI on custom port
        """
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show dependency warnings and diagnostic output",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=DEFAULT_MODEL,
        help=f"CLIP model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help=f"ChromaDB path (FERN_DB_PATH overrides default: {CHROMA_DB_PATH})",
    )
    parser.add_argument(
        "--list-models",
        "-l",
        action="store_true",
        help="List available models and exit",
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # embed subcommand
    embed_parser = subparsers.add_parser(
        "embed",
        help="Index/embed images from a folder",
        description="Index images from a directory into the database."
    )
    embed_parser.add_argument("folder", help="Directory containing images to index")
    embed_parser.add_argument(
        "--reindex",
        "-r",
        action="store_true",
        help="Recompute this folder's embeddings; other folders are preserved",
    )
    embed_parser.add_argument(
        "--batch",
        "-b",
        type=int,
        default=16,
        help="Batch size for processing images (default: 16)",
    )
    embed_parser.add_argument(
        "--media",
        action="store_true",
        help="Also preprocess and index GIF/video assets",
    )
    embed_parser.set_defaults(func=cmd_embed)
    
    # search subcommand
    search_parser = subparsers.add_parser(
        "search",
        help="Search images by text query",
        description="Search for images using a text description."
    )
    search_parser.add_argument("query", nargs="+", help="Search query text")
    search_parser.add_argument(
        "--folder", dest="root_id", help="Search only this saved folder ID (fern folders)"
    )
    search_parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=5,
        help="Number of results (default: 5)",
    )
    search_parser.add_argument(
        "--reranker",
        nargs="?",
        const=DEFAULT_RERANKER_MODEL,
        help=f"Enable multimodal reranking (default model: {DEFAULT_RERANKER_MODEL})",
    )
    search_parser.add_argument(
        "--rerank-limit",
        type=int,
        default=30,
        help="Maximum candidates reranked (default: 30)",
    )
    search_parser.set_defaults(func=cmd_search)
    
    # stats subcommand
    stats_parser = subparsers.add_parser(
        "stats",
        help="Show database statistics",
        description="Display statistics about the indexed collection."
    )
    stats_parser.set_defaults(func=cmd_stats)

    folders_parser = subparsers.add_parser(
        "folders", help="List, refresh, rebuild, or remove saved folders"
    )
    folder_actions = folders_parser.add_subparsers(dest="folder_action")
    folder_actions.add_parser("list", help="List folders in this model's library")
    for action, description in (
        ("refresh", "Resume indexing and add new or changed files"),
        ("rebuild", "Recompute embeddings for this folder only"),
        ("remove", "Remove from the index and keep source files"),
    ):
        action_parser = folder_actions.add_parser(action, help=description)
        action_parser.add_argument("root_id", help="Saved folder ID (fern folders)")
    folders_parser.set_defaults(func=cmd_folders)
    
    # serve subcommand
    serve_parser = subparsers.add_parser(
        "serve",
        help="Launch web UI",
        description="Start the web interface for visual search."
    )
    serve_parser.add_argument(
        "folder",
        nargs="?",
        default=None,
        help="Serve only this indexed folder path, subfolder path, or saved folder ID",
    )
    serve_parser.add_argument(
        "--folder",
        dest="folder_flag",
        metavar="FOLDER",
        default=None,
        help="Serve only this saved folder ID or indexed folder path",
    )
    serve_parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=5000,
        help="Port to run on (default: 5000)",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1)",
    )
    serve_parser.add_argument(
        "--reranker",
        nargs="?",
        const=DEFAULT_RERANKER_MODEL,
        help=f"Enable multimodal reranking (default model: {DEFAULT_RERANKER_MODEL})",
    )
    serve_parser.add_argument(
        "--rerank-limit",
        type=int,
        default=30,
        help="Maximum candidates reranked (default: 30)",
    )
    serve_parser.set_defaults(func=cmd_serve)
    
    argv = sys.argv[1:]
    debug_requested = "--debug" in argv
    args = parser.parse_args([argument for argument in argv if argument != "--debug"])
    args.debug = debug_requested
    
    if args.list_models:
        list_available_models()
        return
    
    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "serve" and args.folder and args.folder_flag:
        parser.error("Specify a folder either positionally or with --folder, not both")

    try:
        args.db_path = str(resolve_db_path(args.db_path))
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    
    try:
        args.func(args)
    except KeyboardInterrupt as exc:
        if not getattr(exc, "_fern_reported", False):
            from fern import terminal as term

            term.interrupted("Server stopped." if args.command == "serve" else "Interrupted.")
        sys.exit(130)


if __name__ == "__main__":
    main()

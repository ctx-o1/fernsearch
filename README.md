# fernsearch

Fern is a beautiful media search engine on steroids with multimodal embeddings, smart frame sampling and VLM reranking.

![alt text](screenshot.png)


## Usage

Install the Python application and start the local web UI:

```bash
uv sync
uv run fern serve
```

Open `http://127.0.0.1:5000`, then enter a folder path in the library drawer to
index your images. The index uses a central per-user data directory, shared by
CLI and web commands regardless of your current folder. The first launch
downloads the AI model; later launches can use the cached model offline.
Browsing an existing library is available while the model loads in the
background. Search and indexing become available when it is ready.

### Database location

Fern uses `platformdirs` to select the default database directory:

| Platform | Default database |
|---|---|
| Windows | `%LOCALAPPDATA%\fernsearch\chromadb` |
| macOS | `~/Library/Application Support/fernsearch/chromadb` |
| Linux | `$XDG_DATA_HOME/fernsearch/chromadb`, or `~/.local/share/fernsearch/chromadb` |

The selection order is `--db-path`, then the `FERN_DB_PATH` environment variable,
then the platform default. Relative overrides are resolved from the current
folder and `~` is expanded. Thumbnails and media previews live under the selected
database directory. Model weights continue to use the existing Hugging Face cache
and its environment settings.

The working directory is never searched automatically for a database. Existing
`./chromadb` indexes and older Windows desktop indexes in
`%APPDATA%\fernsearch\chromadb` are left untouched and are not automatically
copied or merged. Open one explicitly to keep using it:

```powershell
fern --db-path ./chromadb serve
fern --db-path "$env:APPDATA\fernsearch\chromadb" serve

# Or select a database for every command in this PowerShell session:
$env:FERN_DB_PATH = "$env:APPDATA\fernsearch\chromadb"
fern serve
```

### CLI Commands

```bash
# Index images from a folder
fern embed /path/to/images

# Search for images
fern search "red car"
```

```sh
# Use a different CLIP model
fern --model openai/clip-vit-large-patch14 embed /path/to/images \
--batch 32

# Recompute this folder's embeddings; other folders are preserved
fern embed /path/to/images --reindex

# List available models
fern --list-models
```

### UI 

Start the web server

```bash
fern serve
```

Home opens with a random photo selection in the composition layout. Press `L`
to switch between composition and fixed grid. Use the separate Atlas switch in
the header to explore the map; see [LAYOUTS.md](LAYOUTS.md) for controls and layout
details.

### Saved folders

Indexing a directory registers it as a recursive library root. Saved roots are
per model. Register each parent once; overlapping roots are rejected, and nested
directories are available as views of their parent root.

```powershell
fern embed "D:\Photos"
fern folders
fern folders refresh ROOT_ID
fern folders rebuild ROOT_ID
fern search "red car" --folder ROOT_ID
fern folders remove ROOT_ID
```

Use the ID printed by `fern folders` in place of `ROOT_ID`. Refresh rescans and
skips unchanged files, so it also resumes interrupted indexing. Rebuild recomputes
embeddings for that root without clearing other folders. Removing a folder deletes
its index records and generated media previews; source files stay on disk.
Folder listing and removal work without loading the AI model.

The Library drawer shows saved folders, indexed asset counts, and the last run's
outcome. Successful batches persist as indexing proceeds. A last-run summary
survives restarts; an interrupted run can be refreshed to finish the work. The
summary describes the last scan, rather than continuously monitoring the disk.
Automatic cleanup of records for moved or deleted source files is not included.

Choose a saved folder in Library to scope browsing and search. A subfolder view filters the
atlas to that directory and its descendants while preserving the library map's
coordinates. Text and image searches operate on the selected registered root;
the UI identifies this scope when viewing a nested directory. Separate per-folder
projections, filesystem watchers, and overlapping registered roots are deferred.

Embedded Chroma databases have one owning Fern process at a time. Run CLI
indexing before starting `fern serve`, or use the running web UI's Library
actions to index and browse together. A second Fern process using the same
database exits with an explanation before opening Chroma. A different
`--db-path` can be used for a separate library.

Inside the owner process, a nonblocking writer lock coordinates mutations and
atlas vector snapshots. While indexing, an existing consistent atlas stays
available; a first atlas build waits until indexing finishes. All folders still
share one vector collection per embedding model.

## Development checks

```bash
uv sync --extra dev
uv run pytest -q
node --test tests/*.test.cjs
```

The UI checks use Node's built-in test runner and require no npm dependencies.

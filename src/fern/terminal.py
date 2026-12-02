"""Minimal, restrained terminal UI helpers built on Rich.

Design language: monochrome + muted graphite metadata + subtle semantic accents
(sage green, amber, crimson). No rainbow syntax highlighting or heavy boxes.
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from typing import Iterable, Iterator, Sequence, Tuple


def _supports_unicode(stream) -> bool:
    encoding = (getattr(stream, "encoding", None) or "").lower()
    return "utf" in encoding


def _glyphs(stream) -> dict[str, str]:
    if _supports_unicode(stream):
        return {
            "ok": "✓",
            "warn": "!",
            "err": "×",
            "dot": "·",
            "bar_on": "━",
            "bar_off": "─",
        }
    return {
        "ok": "ok",
        "warn": "!",
        "err": "x",
        "dot": "|",
        "bar_on": "#",
        "bar_off": "-",
    }


def _console(stderr: bool = False):
    from rich.console import Console

    stream = sys.stderr if stderr else sys.stdout
    return Console(
        file=stream,
        highlight=False,
        soft_wrap=True,
        legacy_windows=False if _supports_unicode(stream) else None,
    )


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {rem:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def _escape(value: object) -> str:
    from rich.markup import escape

    return escape(str(value))


def heading(title: str, subtitle: str = "") -> None:
    console = _console()
    g = _glyphs(sys.stdout)
    if subtitle:
        console.print(f"\n  [bold]{_escape(title)}[/bold] [dim]{g['dot']} {_escape(subtitle)}[/dim]")
    else:
        console.print(f"\n  [bold]{_escape(title)}[/bold]")


def kv(rows: Sequence[Tuple[str, str]], *, indent: str = "  ") -> None:
    if not rows:
        return
    console = _console()
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        padded = f"{label}:".ljust(width + 1)
        console.print(f"{indent}[dim]{_escape(padded)}[/dim] {_escape(value)}")


def ok(message: str, detail: str = "") -> None:
    console = _console()
    g = _glyphs(sys.stdout)
    suffix = f" [dim]{g['dot']} {_escape(detail)}[/dim]" if detail else ""
    console.print(f"  [green]{g['ok']}[/green] {_escape(message)}{suffix}")


def info(message: str, detail: str = "") -> None:
    console = _console()
    g = _glyphs(sys.stdout)
    suffix = f" [dim]{g['dot']} {_escape(detail)}[/dim]" if detail else ""
    console.print(f"  [dim]{_escape(message)}[/dim]{suffix}")


def warn(message: str, *, stderr: bool = False) -> None:
    console = _console(stderr=stderr)
    stream = sys.stderr if stderr else sys.stdout
    g = _glyphs(stream)
    console.print(f"  [yellow]{g['warn']}[/yellow] {_escape(message)}")


def err(message: str) -> None:
    console = _console(stderr=True)
    g = _glyphs(sys.stderr)
    console.print(f"  [red]{g['err']}[/red] {_escape(message)}")


def interrupted(message: str = "Interrupted.") -> None:
    console = _console(stderr=True)
    g = _glyphs(sys.stderr)
    console.print(f"\n  [yellow]{g['warn']}[/yellow] [dim]{_escape(message)}[/dim]")


@contextmanager
def status(message: str) -> Iterator[None]:
    """Show a clean transient braille spinner on interactive terminals.

    On non-TTY streams (CI, pipes, pytest capsys), prints the status line
    immediately so logs stay linear and deterministic.
    """
    console = _console()
    if not console.is_terminal:
        console.print(f"  {_escape(message)}")
        yield
        return

    with console.status(f" [dim]{_escape(message)}[/dim]", spinner="dots", spinner_style="dim"):
        yield


@contextmanager
def scan_progress(root: object) -> Iterator[object]:
    """Stream filesystem scan progress cleanly without leaving clutter behind."""
    out = _console()
    err_console = _console(stderr=True)
    if not err_console.is_terminal:
        out.print(f"  Scanning {_escape(root)}...")

        def noop_advance(_n: int = 1) -> None:
            return None

        yield noop_advance
        return

    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    progress = Progress(
        SpinnerColumn("dots", style="dim"),
        TextColumn(" [bold]Scanning[/bold]"),
        TextColumn("[dim]{task.fields[target]}[/dim]"),
        TextColumn("[dim]{task.completed:,} paths[/dim]"),
        TimeElapsedColumn(),
        console=err_console,
        transient=True,
    )
    with progress:
        task_id = progress.add_task("Scanning", total=None, target=_escape(root))
        count = 0

        def advance(n: int = 1) -> None:
            nonlocal count
            count += n
            if count % 64 == 0:
                progress.update(task_id, completed=count)

        try:
            yield advance
        finally:
            progress.update(task_id, completed=count)


class _ImageProgress:
    """Thin wrapper over Rich Progress with clean non-TTY fallback."""

    def __init__(self, total: int, desc: str = "Indexing") -> None:
        self.total = total
        self.desc = desc
        self.completed = 0
        self.status_note = ""
        self._err = _console(stderr=True)
        self._progress = None
        self._task_id = None
        self._started = time.monotonic()

    def __enter__(self) -> "_ImageProgress":
        self._started = time.monotonic()
        if not self._err.is_terminal:
            return self

        from rich.progress import (
            BarColumn,
            MofNCompleteColumn,
            Progress,
            ProgressColumn,
            SpinnerColumn,
            TextColumn,
            TimeRemainingColumn,
        )
        from rich.text import Text

        class _RateColumn(ProgressColumn):
            def render(self, task) -> Text:
                speed = task.finished_speed or task.speed
                if not speed:
                    return Text("— img/s", style="dim")
                return Text(f"{speed:,.1f} img/s", style="dim")

        self._progress = Progress(
            TextColumn("  "),
            SpinnerColumn("dots", style="dim"),
            TextColumn("[bold]{task.description}[/bold]"),
            BarColumn(
                bar_width=28,
                style="bright_black",
                complete_style="green",
                finished_style="green",
                pulse_style="dim",
            ),
            MofNCompleteColumn(),
            _RateColumn(),
            TimeRemainingColumn(compact=True),
            TextColumn("[dim]{task.fields[note]}[/dim]"),
            console=self._err,
            transient=False,
        )
        self._progress.__enter__()
        self._task_id = self._progress.add_task(self.desc, total=self.total, note="")
        return self

    def advance(self, count: int, *, failed: int = 0) -> None:
        self.completed += count
        g = _glyphs(sys.stderr)
        self.status_note = f"{g['dot']} {failed} failed" if failed else ""
        if self._progress is not None and self._task_id is not None:
            self._progress.update(
                self._task_id, advance=count, note=self.status_note
            )

    def log_error(self, message: str) -> None:
        g = _glyphs(sys.stderr)
        escaped = _escape(message)
        if self._progress is not None:
            self._progress.console.print(f"  [red]{g['err']}[/red] {escaped}")
        else:
            self._err.print(f"  [red]{g['err']}[/red] {escaped}")

    @property
    def elapsed(self) -> float:
        return max(0.0, time.monotonic() - self._started)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._progress is not None:
            self._progress.__exit__(exc_type, exc, tb)
        else:
            note = f"  {self.status_note}" if self.status_note else ""
            self._err.print(f"  {_escape(self.desc)}  {self.completed}/{self.total}{_escape(note)}")


def indexing_progress(total: int, desc: str = "Indexing") -> _ImageProgress:
    return _ImageProgress(total=total, desc=desc)


def print_models(models: Sequence[str], default_model: str) -> None:
    console = _console()
    heading("fern", "models")
    console.print()
    for model in models:
        org, _, name = model.partition("/")
        tag = "  [green]default[/green]" if model == default_model else ""
        if name:
            console.print(f"  [dim]{_escape(org)}/[/dim][bold]{_escape(name)}[/bold]{tag}")
        else:
            console.print(f"  [bold]{_escape(model)}[/bold]{tag}")
    console.print()
    info("fern embed <folder> --model <name>")


def print_folders(db_path: str, model_name: str, folders: Sequence[dict]) -> None:
    console = _console()
    g = _glyphs(sys.stdout)
    heading("fern", "folders")
    kv([("Database", db_path), ("Model", model_name)])
    console.print()
    if not folders:
        info("No folders registered", "run `fern embed <folder>`")
        return

    id_width = max(len(str(f["id"])) for f in folders)
    for folder in folders:
        last_run = folder.get("last_run") or {}
        state = str(last_run.get("status") or "not indexed")
        unavailable = folder.get("available") is False
        if unavailable:
            state += " (unavailable)"

        if state == "completed":
            mark, state_style = f"[green]{g['ok']}[/green]", "dim"
        elif state in {"failed"} or unavailable:
            mark, state_style = f"[red]{g['err']}[/red]", "red"
        elif state in {"interrupted", "completed_with_errors", "running"}:
            mark, state_style = f"[yellow]{g['warn']}[/yellow]", "yellow"
        else:
            mark, state_style = f"[dim]{g['dot']}[/dim]", "dim"

        fid = str(folder["id"]).ljust(id_width)
        count = f"{int(folder.get('count', 0)):,} assets".rjust(14)
        console.print(
            f"  {mark} [bold]{_escape(fid)}[/bold]  {count}  [{state_style}]{_escape(state)}[/{state_style}]"
        )
        console.print(f"    [dim]{_escape(folder['path'])}[/dim]")


def print_search_results(
    query: str,
    collection: str,
    total_images: int,
    results: Sequence[Tuple[str, float]],
) -> None:
    console = _console()
    g = _glyphs(sys.stdout)
    heading("fern", f'"{query}"')
    info(f"{collection} {g['dot']} {total_images:,} images")
    console.print()
    if not results:
        info("No matching images found.")
        return

    bar_len = 10
    for idx, (path, score) in enumerate(results, 1):
        clamped = max(0.0, min(1.0, float(score)))
        filled = round(clamped * bar_len)
        bar = (
            f"[green]{g['bar_on'] * filled}[/green]"
            f"[bright_black]{g['bar_off'] * (bar_len - filled)}[/bright_black]"
        )
        pct = f"{clamped * 100:5.1f}%"
        name = os.path.basename(path)
        parent = os.path.dirname(path)
        console.print(f"  [dim]{idx:2d}[/dim]  {bar}  [dim]{pct}[/dim]  [bold]{_escape(name)}[/bold]")
        if parent:
            console.print(f"      [dim]{_escape(parent)}[/dim]")


def print_startup_summary(summary_text: str) -> None:
    """Render server.format_startup_summary with restrained typography."""
    console = _console()
    g = _glyphs(sys.stdout)
    lines = summary_text.splitlines()
    if not lines:
        return
    console.print()
    console.print(f"  [green]{g['ok']}[/green] [bold]{_escape(lines[0])}[/bold]")
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            console.print()
            continue
        if stripped.startswith("Press Ctrl+C"):
            console.print(f"  [dim]{_escape(stripped)}[/dim]")
            continue
        if "  " in stripped:
            label, value = stripped.split("  ", 1)
            value = value.strip()
            escaped_val = _escape(value)
            if value.startswith("http://") or value.startswith("https://"):
                escaped_val = f"[bold underline]{escaped_val}[/bold underline]"
            console.print(f"    [dim]{_escape(label.ljust(12))}[/dim]  {escaped_val}")
        else:
            console.print(f"  {_escape(stripped)}")
    console.print()

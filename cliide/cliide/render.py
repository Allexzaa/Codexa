"""Rich rendering utilities — syntax highlighting, diffs, spinners, status."""
from __future__ import annotations

import asyncio
import shutil
import sys
import time
from contextlib import contextmanager
from typing import Generator

from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich import box
from rich.live import Live
from rich.spinner import Spinner

# Single console instance — respects TTY detection
console = Console(stderr=False, highlight=False)
err_console = Console(stderr=True, highlight=False)

# Are we writing to a real terminal?
IS_TTY = sys.stdout.isatty()


# ── Text output ──────────────────────────────────────────────────────────────

def print_stream(text: str) -> None:
    """Print streaming text delta. No newline."""
    console.print(text, end="", markup=False, highlight=False)


def print_response(text: str) -> None:
    """Print a completed model response with markdown rendering."""
    from rich.markdown import Markdown
    console.print(Markdown(text))


def print_error(message: str) -> None:
    err_console.print(f"[bold red]Error:[/bold red] {message}")


def print_warning(message: str) -> None:
    console.print(f"[bold yellow]Warning:[/bold yellow] {message}")


def print_info(message: str) -> None:
    console.print(f"[dim]{message}[/dim]")


def print_success(message: str) -> None:
    console.print(f"[bold green]✓[/bold green] {message}")


# ── Progress / status ────────────────────────────────────────────────────────

@contextmanager
def spinner(message: str) -> Generator[None, None, None]:
    """Show a spinner with message while the block runs."""
    if IS_TTY:
        with Live(Spinner("dots", text=message), console=err_console, refresh_per_second=20):
            yield
    else:
        err_console.print(message)
        yield


_TOOL_VERB: dict[str, str] = {
    "read_file":    "Reading ",
    "write_file":   "Writing ",
    "edit_file":    "Editing ",
    "bash":         "Bash    ",
    "glob":         "Glob    ",
    "grep":         "Grep    ",
    "list_dir":     "List    ",
    "web_fetch":    "Fetch   ",
    "request_plan": "Plan    ",
}


def print_turn_progress(turn: int, tool_name: str, tool_arg: str) -> None:
    """Print ● Reading  src/foo.py  [turn N]  — Claude Code style."""
    verb = _TOOL_VERB.get(tool_name, f"{tool_name:<8}")
    cols = shutil.get_terminal_size((80, 24)).columns
    turn_label = f"  [{turn}]"
    prefix = f"  ● {verb}  "
    max_arg = max(10, cols - len(prefix) - len(turn_label) - 1)
    arg_display = tool_arg[:max_arg] + "…" if len(tool_arg) > max_arg else tool_arg
    t = Text()
    t.append("  ● ", style="dim")
    t.append(verb, style="bold")
    t.append(arg_display, style="dim")
    t.append(turn_label, style="dim")
    console.print(t)


_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


async def run_thinking_spinner(start_time: float) -> None:
    """
    Animate '⠋ Thinking... 1.2s' in-place until cancelled.
    Clears the line on cancellation so streaming text starts clean.
    """
    i = 0
    try:
        while True:
            elapsed = time.monotonic() - start_time
            char = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
            sys.stdout.write(f"\r  {char} \033[2mThinking...\033[0m {elapsed:.1f}s")
            sys.stdout.flush()
            i += 1
            await asyncio.sleep(0.1)
    except asyncio.CancelledError:
        sys.stdout.write("\r\033[2K")
        sys.stdout.flush()


def print_token_usage(prompt_tokens: int, completion_tokens: int) -> None:
    console.print(
        f"[dim][↑ {prompt_tokens} | ↓ {completion_tokens} tokens][/dim]"
    )


def print_ctx_pressure(pct: float) -> None:
    color = "green" if pct < 0.5 else ("yellow" if pct < 0.7 else "red")
    console.print(f"[{color}][ctx: {pct:.0%}][/{color}]", end=" ")


# ── Diff rendering ────────────────────────────────────────────────────────────

def print_diff_collapsed(diff_lines: list[str], path: str, max_show: int = 16) -> None:
    """
    Compact diff view: stats header + only changed lines (no context lines).
    Shows at most max_show +/- lines. Caller should offer [v] to show full diff.
    """
    added = sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---"))
    is_new = removed == 0 and added > 0

    header = Text()
    if is_new:
        header.append("New file: ", style="bold")
        header.append(path)
        header.append(f"  +{added} lines", style="green")
    else:
        header.append("Edit: ", style="bold")
        header.append(path + "  ")
        header.append(f"+{added}", style="bold green")
        header.append(" ")
        header.append(f"-{removed}", style="bold red")
    console.print(header)

    # Only +/- lines (skip context and @@ headers)
    changed = [
        l for l in diff_lines
        if (l.startswith("+") or l.startswith("-"))
        and not l.startswith("+++") and not l.startswith("---")
    ]

    for line in changed[:max_show]:
        t = Text()
        stripped = line.rstrip("\n")
        if line.startswith("+"):
            t.append(f"  {stripped}", style="green")
        else:
            t.append(f"  {stripped}", style="red")
        console.print(t)

    remaining = len(changed) - max_show
    if remaining > 0:
        console.print(f"  [dim]… {remaining} more line(s) — enter [v] to view full diff[/dim]")


def print_diff(diff_lines: list[str], path: str) -> None:
    """Render a full unified diff with syntax highlighting."""
    console.print(f"[bold]Full diff:[/bold] {path}")
    diff_text = "\n".join(diff_lines)
    syntax = Syntax(diff_text, "diff", theme="monokai", line_numbers=False)
    console.print(syntax)


# ── Plan gate table ───────────────────────────────────────────────────────────

def print_plan_table(changes: list[dict], rationale: str) -> None:
    """Render the plan-before-execute table."""
    console.print()
    console.print(f"[bold]Plan[/bold] — {len(changes)} file(s) to modify:")
    console.print(f"[dim]Rationale:[/dim] {rationale}")
    console.print()

    table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("#", style="dim", width=3)
    table.add_column("File", style="cyan")
    table.add_column("Change")

    for i, change in enumerate(changes, 1):
        table.add_row(str(i), change.get("file", "?"), change.get("description", ""))

    console.print(table)


def print_plan_prompt() -> None:
    console.print(
        "[bold][[green]y[/green]][/bold] execute   "
        "[bold][[red]n[/red]][/bold] cancel   "
        "[bold][[yellow]e[/yellow]][/bold] edit plan   "
        "[bold][[cyan]p[/cyan]][/bold] per-item",
        end="  ",
    )


# ── Mode switch ───────────────────────────────────────────────────────────────

MODE_COLORS = {
    "explore": "cyan",
    "plan": "yellow",
    "edit": "green",
    "review": "blue",
    "default": "white",
}

MODE_SUMMARIES = {
    "explore": "Read-only tools. Fast model. Max 5 turns.",
    "plan": "Plan-only tools. Main model. Max 10 turns.",
    "edit": "All tools. Main model. Max 20 turns.",
    "review": "Read-only tools. Fast model. Max 5 turns.",
    "default": "All tools. Main model. Max 20 turns.",
}


def print_mode_switch(mode: str) -> None:
    color = MODE_COLORS.get(mode, "white")
    summary = MODE_SUMMARIES.get(mode, "")
    console.print(f"[{color}][{mode}][/{color}] {summary}")


# ── Startup ───────────────────────────────────────────────────────────────────

def print_startup(
    working_dir_display: str,
    detection: str,
    main_model: str,
    main_ok: bool,
    fast_model: str,
    fast_ok: bool,
) -> None:
    ok = "[bold green]✓[/bold green]"
    fail = "[bold red]✗[/bold red]"
    console.print(f"[bold]cliide[/bold]  {working_dir_display}  [dim]({detection})[/dim]")
    console.print(f"  main  {ok if main_ok else fail} {main_model}")
    console.print(f"  fast  {ok if fast_ok else fail} {fast_model}")
    console.print()


# ── Help table ────────────────────────────────────────────────────────────────

def print_help(commands: dict[str, str]) -> None:
    table = Table(box=box.SIMPLE, show_header=False)
    table.add_column("Command", style="bold cyan", width=24)
    table.add_column("Description")
    for cmd, desc in commands.items():
        table.add_row(cmd, desc)
    console.print(table)

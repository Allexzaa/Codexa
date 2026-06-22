"""Tool implementations and OpenAI-schema registry."""
from __future__ import annotations

import asyncio
import fnmatch
import glob as _glob
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Config
from .permissions import PermissionManager, make_diff, make_new_file_diff


# ── Sentinel for plan gate ────────────────────────────────────────────────────

@dataclass
class PlanGateRequired:
    changes: list[dict]   # [{file, description}, ...]
    rationale: str


# ── Path validation ────────────────────────────────────────────────────────────

def _validate_path(raw: str, working_dir: Path) -> Path:
    """
    Resolve path and verify it is inside working_dir.
    Raises ValueError if outside.
    """
    resolved_wd = working_dir.resolve()
    if os.path.isabs(raw):
        candidate = Path(raw).resolve()
    else:
        candidate = (working_dir / raw).resolve()

    # Python 3.9+ Path.is_relative_to
    try:
        candidate.relative_to(resolved_wd)
    except ValueError:
        raise ValueError(
            f"Path {candidate} is outside project root {resolved_wd} — "
            f"use --dangerous to allow access outside the project root"
        )
    return candidate


def _backup(path: Path, working_dir: Path) -> None:
    """Copy file to .cliide/backups/<relative>.<timestamp>.bak"""
    try:
        rel = path.relative_to(working_dir)
    except ValueError:
        rel = Path(path.name)
    ts = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    backup_path = working_dir / ".cliide" / "backups" / rel.parent / f"{rel.name}.{ts}.bak"
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backup_path)


def _atomic_write(path: Path, content: str) -> None:
    """Write to .tmp in same directory, then os.rename (atomic on POSIX)."""
    tmp = path.parent / (path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.rename(tmp, path)


def _is_binary(path: Path) -> bool:
    """Scan first 1KB for null bytes."""
    try:
        chunk = path.read_bytes()[:1024]
        return b"\x00" in chunk
    except OSError:
        return False


def _truncate_output(output: str, max_kb: int) -> str:
    """Keep first and last (max_kb/2) KB with separator if output exceeds limit."""
    limit = max_kb * 1024
    if len(output) <= limit:
        return output
    half = limit // 2
    omitted = len(output) - 2 * half
    return (
        output[:half]
        + f"\n--- output truncated ({omitted} bytes omitted) ---\n"
        + output[-half:]
    )


# ── Tool implementations ──────────────────────────────────────────────────────

async def read_file(
    path: str, working_dir: Path, cfg: Config,
    start_line: int | None = None, end_line: int | None = None
) -> str:
    resolved = _validate_path(path, working_dir)

    if not resolved.exists():
        return f"Error: file not found: {path}"
    if not resolved.is_file():
        return f"Error: not a file: {path}"
    if _is_binary(resolved):
        return f"Error: binary file (skipped): {path}"

    size = resolved.stat().st_size
    max_bytes = cfg.max_file_size_mb * 1024 * 1024
    if size > max_bytes:
        return f"Error: file too large ({size // 1024}KB > {cfg.max_file_size_mb}MB limit): {path}"

    content = resolved.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines(keepends=True)

    if start_line is not None or end_line is not None:
        s = (start_line - 1) if start_line else 0
        e = end_line if end_line else len(lines)
        lines = lines[s:e]
        start_num = s + 1
    else:
        start_num = 1

    numbered = "".join(f"{i + start_num:4d}  {line}" for i, line in enumerate(lines))
    return numbered


async def write_file(
    path: str, content: str, working_dir: Path, cfg: Config,
    perms: PermissionManager
) -> str:
    resolved = _validate_path(path, working_dir)

    # Build diff for preview
    if resolved.exists():
        old_content = resolved.read_text(encoding="utf-8", errors="replace")
        diff = make_diff(old_content, content, path)
    else:
        old_content = None
        diff = make_new_file_diff(content, path)

    approved = perms.request_confirm_once("write_file", str(resolved), diff)
    if not approved:
        return "Denied by user."

    if old_content is not None:
        _backup(resolved, working_dir)

    resolved.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(resolved, content)
    return f"Written: {path}"


async def edit_file(
    path: str, old_string: str, new_string: str,
    working_dir: Path, cfg: Config, perms: PermissionManager,
    replace_all: bool = False
) -> str:
    resolved = _validate_path(path, working_dir)

    if not resolved.exists():
        return f"Error: file not found: {path}"
    if _is_binary(resolved):
        return f"Error: binary file: {path}"

    original = resolved.read_text(encoding="utf-8", errors="replace")
    count = original.count(old_string)

    if count == 0:
        return f"Error: string not found in {path}"
    if count > 1 and not replace_all:
        return (
            f"Error: found {count} matches in {path} — "
            f"provide more context to make it unique, or use replace_all=true"
        )

    updated = original.replace(old_string, new_string) if replace_all else \
              original.replace(old_string, new_string, 1)

    diff = make_diff(original, updated, path)
    approved = perms.request_confirm_once("edit_file", str(resolved), diff)
    if not approved:
        return "Denied by user."

    _backup(resolved, working_dir)
    _atomic_write(resolved, updated)
    replacements = count if replace_all else 1
    return f"Edited: {path} ({replacements} replacement{'s' if replacements != 1 else ''})"


async def bash(
    command: str, working_dir: Path, cfg: Config, perms: PermissionManager
) -> str:
    if not command or not command.strip():
        return "Error: empty command"

    # Blocklist check
    blocked_msg = perms.check_bash(command)
    if blocked_msg:
        return f"Error: {blocked_msg}"

    # Permission prompt
    approved = perms.request_confirm_always("bash", command)
    if not approved:
        return "Denied by user."

    try:
        proc = await asyncio.wait_for(
            asyncio.create_subprocess_shell(
                command,
                cwd=str(working_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            ),
            timeout=cfg.tool_timeout_seconds,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=cfg.tool_timeout_seconds)
        output = stdout.decode("utf-8", errors="replace")
        output = _truncate_output(output, cfg.max_bash_output_kb)
        if proc.returncode != 0:
            return f"Exit code {proc.returncode}:\n{output}"
        return output or "(no output)"
    except asyncio.TimeoutError:
        return f"Error: command timed out after {cfg.tool_timeout_seconds}s"
    except Exception as e:
        return f"Error: {e}"


async def glob_tool(pattern: str, working_dir: Path, cfg: Config) -> str:
    matches = _glob.glob(str(working_dir / "**" / pattern), recursive=True)
    # Also try non-recursive pattern
    matches += _glob.glob(str(working_dir / pattern))
    # Deduplicate, make relative
    seen: set[str] = set()
    results: list[str] = []
    for m in matches:
        try:
            rel = str(Path(m).relative_to(working_dir))
        except ValueError:
            rel = m
        if rel not in seen:
            seen.add(rel)
            results.append(rel)

    results.sort()
    if len(results) > cfg.max_glob_results:
        notice = f"\n(Showing first {cfg.max_glob_results} of {len(results)} matches — refine pattern to narrow results)"
        results = results[:cfg.max_glob_results]
        return "\n".join(results) + notice
    return "\n".join(results) if results else "(no matches)"


async def grep_tool(
    pattern: str, working_dir: Path, cfg: Config,
    include: str | None = None,
    context_lines: int = 0,
    fixed_string: bool = False,
) -> str:
    context_lines = max(0, min(context_lines, 5))
    cmd = ["grep", "-rn"]
    if fixed_string:
        cmd.append("-F")
    if include:
        cmd += ["--include", include]
    cmd += [f"-C{context_lines}", pattern, "."]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(working_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
        output = stdout.decode("utf-8", errors="replace")
        # rc=1 → no matches (normal); rc=2 → grep error (bad regex, etc.)
        if proc.returncode == 2:
            err = stderr.decode("utf-8", errors="replace").strip()
            return f"Error: grep failed: {err}"
    except asyncio.TimeoutError:
        return "Error: grep timed out"
    except Exception as e:
        return f"Error: {e}"

    lines = output.splitlines()
    if len(lines) > cfg.max_grep_results:
        lines = lines[:cfg.max_grep_results]
        lines.append(f"... (truncated at {cfg.max_grep_results} lines)")
    return "\n".join(lines) if lines else "(no matches)"


async def list_dir(path: str, working_dir: Path) -> str:
    resolved = _validate_path(path or ".", working_dir)
    if not resolved.is_dir():
        return f"Error: not a directory: {path}"

    entries = []
    try:
        for entry in sorted(resolved.iterdir(), key=lambda e: (e.is_file(), e.name)):
            stat = entry.stat()
            kind = "d" if entry.is_dir() else "f"
            size = f"{stat.st_size:>8}" if entry.is_file() else "        "
            try:
                rel = entry.relative_to(working_dir)
            except ValueError:
                rel = entry.name
            entries.append(f"{kind} {size}  {rel}")
    except PermissionError as e:
        return f"Error: {e}"

    return "\n".join(entries) if entries else "(empty directory)"


async def web_fetch(url: str, cfg: Config) -> str:
    try:
        import httpx
        from html.parser import HTMLParser

        class _TextExtractor(HTMLParser):
            def __init__(self):
                super().__init__()
                self.text_parts: list[str] = []
                self._skip = False
            def handle_starttag(self, tag, attrs):
                if tag in ("script", "style"):
                    self._skip = True
            def handle_endtag(self, tag):
                if tag in ("script", "style"):
                    self._skip = False
            def handle_data(self, data):
                if not self._skip:
                    stripped = data.strip()
                    if stripped:
                        self.text_parts.append(stripped)

        async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            ct = resp.headers.get("content-type", "")
            if "html" in ct:
                parser = _TextExtractor()
                parser.feed(resp.text)
                return "\n".join(parser.text_parts)
            return resp.text
    except Exception as e:
        return f"Error fetching {url}: {e}"


def request_plan_tool(
    changes: list[dict], rationale: str
) -> PlanGateRequired:
    """Returns a PlanGateRequired sentinel — intercepted by agent loop."""
    return PlanGateRequired(changes=changes, rationale=rationale)


# ── OpenAI tool schemas ───────────────────────────────────────────────────────

TOOL_SCHEMAS: dict[str, dict] = {
    "read_file": {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file with line numbers. Optionally specify a line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to project root"},
                    "start_line": {"type": "integer", "description": "First line to read (1-indexed)"},
                    "end_line": {"type": "integer", "description": "Last line to read (inclusive)"},
                },
                "required": ["path"],
            },
        },
    },
    "write_file": {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write (overwrite) a file with new content. Shows diff before writing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    "edit_file": {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace a unique string in a file. If the string appears more than once, "
                "use replace_all=true or provide more context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string", "description": "Exact string to find"},
                    "new_string": {"type": "string", "description": "Replacement string"},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    "bash": {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command. cwd is always the project root. Shell state does NOT persist between calls — each call starts a fresh shell. Do not rely on cd or variable exports from a prior call; use absolute paths instead.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                },
                "required": ["command"],
            },
        },
    },
    "glob": {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files matching a glob pattern in the project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern, e.g. **/*.py"},
                },
                "required": ["pattern"],
            },
        },
    },
    "grep": {
        "type": "function",
        "function": {
            "name": "grep",
            "description": (
                "Search file contents. Uses GNU BRE by default. "
                "For symbol/name lookups (e.g. finding all uses of a class or function), "
                "set fixed_string=true — no regex escaping needed and no rc=2 errors."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Search pattern (BRE regex, or literal string if fixed_string=true)"},
                    "include": {"type": "string", "description": "File glob filter, e.g. *.py"},
                    "context_lines": {
                        "type": "integer",
                        "description": "Lines of context before/after match (0-5)",
                    },
                    "fixed_string": {
                        "type": "boolean",
                        "description": "Treat pattern as a literal string (no regex). Use this for searching symbol names, function calls, or any text with special characters like ( ) . *",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    "list_dir": {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List directory contents with type and size metadata.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default: project root)"},
                },
                "required": [],
            },
        },
    },
    "web_fetch": {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch a URL and return its text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to fetch"},
                },
                "required": ["url"],
            },
        },
    },
    "request_plan": {
        "type": "function",
        "function": {
            "name": "request_plan",
            "description": (
                "Signal that you intend to modify more than 2 files. "
                "Call this BEFORE any write_file or edit_file calls when a task touches multiple files. "
                "The user will review and approve your plan before you proceed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "changes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "file": {"type": "string"},
                                "description": {"type": "string"},
                            },
                            "required": ["file", "description"],
                        },
                        "description": "List of files to modify with descriptions",
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Why these changes are needed together",
                    },
                },
                "required": ["changes", "rationale"],
            },
        },
    },
}


async def execute_tool(
    name: str,
    arguments: dict,
    working_dir: Path,
    cfg: Config,
    perms: PermissionManager,
    current_mode: str = "default",
) -> str | PlanGateRequired:
    """
    Dispatch a tool call. Returns a string result or PlanGateRequired sentinel.
    Raises ValueError for unknown tools.
    """
    try:
        if name == "read_file":
            return await read_file(
                arguments["path"], working_dir, cfg,
                arguments.get("start_line"), arguments.get("end_line"),
            )
        elif name == "write_file":
            return await write_file(
                arguments["path"], arguments["content"], working_dir, cfg, perms
            )
        elif name == "edit_file":
            return await edit_file(
                arguments["path"], arguments["old_string"], arguments["new_string"],
                working_dir, cfg, perms, arguments.get("replace_all", False),
            )
        elif name == "bash":
            return await bash(arguments["command"], working_dir, cfg, perms)
        elif name == "glob":
            return await glob_tool(arguments["pattern"], working_dir, cfg)
        elif name == "grep":
            return await grep_tool(
                arguments["pattern"], working_dir, cfg,
                arguments.get("include"), arguments.get("context_lines", 0),
                arguments.get("fixed_string", False),
            )
        elif name == "list_dir":
            return await list_dir(arguments.get("path", "."), working_dir)
        elif name == "web_fetch":
            return await web_fetch(arguments["url"], cfg)
        elif name == "request_plan":
            if current_mode == "plan":
                return json.dumps({"status": "already in plan mode"}, sort_keys=True)
            return request_plan_tool(arguments["changes"], arguments["rationale"])
        else:
            return f"Error: unknown tool '{name}'"
    except KeyError as e:
        return f"Error: missing required argument {e} for tool '{name}'"
    except ValueError as e:
        return f"Error: {e}"

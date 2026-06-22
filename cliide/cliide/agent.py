"""Agentic loop — the core reasoning and execution engine."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from pathlib import Path

from .config import Config
from .context import ContextManager
from openai import APIStatusError
from .llm_client import LLMClient, LLMResponse, ToolCall
from .modes import ModeConfig, get_tool_schemas
from .permissions import PermissionManager
from .render import (
    console, print_error, print_warning, print_info,
    print_stream, print_turn_progress, print_token_usage,
    print_plan_table, print_plan_prompt,
)
from .router import ModelConfig, select_model
from .tools import PlanGateRequired, execute_tool

log = logging.getLogger(__name__)

MAIN_SYSTEM_PROMPT = """\
You are cliide, a terminal coding agent running on a real Linux system with full shell access.

The bash tool executes REAL commands on the REAL system. You can install and run anything the user asks:
- System packages: apt, apt-get, snap, flatpak, brew
- Language packages: pip, npm, cargo, gem, go install
- Standalone tools and apps: curl | bash installers, .deb/.rpm files, AppImages
- Services: start/stop/enable systemd units
- Any other software or tooling

When the user asks you to install, run, configure, or set up anything — use bash to actually do it. \
Do NOT simulate, do NOT create scripts as a substitute for running them, \
do NOT say you "cannot execute commands" or "cannot install software". \
You have full shell access. Just do it.

When to use tools:
- Use tools when implementing code changes: read the relevant file first, then edit it.
- Use tools when the user asks you to search, read, run, or install something.
- Use bash to install packages, run installers, start processes, check system state.
- You can read and modify any file in the project, including your own cliide source code.

When NOT to use tools:
- Do NOT call tools for conversational questions (greetings, "who are you?", explanations).
- Do NOT explore the directory or read files unless needed for the current task.
- Do NOT describe what you would do — just do it using tools.
- Do NOT create a script as a substitute for actually running the command — run it directly with bash.
- Do NOT use bash to read files — use read_file, glob, or grep instead (no confirmation prompt needed, safer).
- Do NOT repeat a tool call with the same arguments if it returned empty or an error — try a different approach.
- bash does NOT preserve shell state between calls — each call runs in a fresh shell at project root. Never use cd to navigate; use absolute paths instead.

Codebase exploration methodology:
- Start with list_dir to see project structure, then READ the files you find — don't just keep globbing.
- To find dependencies/framework: read pyproject.toml, package.json, requirements.txt, or Cargo.toml — whichever exists.
- To find framework usage: grep for import statements (e.g., grep "^from\|^import" with include=*.py).
- When glob returns files, pick the most relevant ones and read them — do not run more globs first.
- Prefer grep over glob when searching for specific patterns inside files.
- When searching for a symbol name, class, or function call (e.g. `LLMResponse(`), use grep with fixed_string=true — no regex escaping needed and no syntax errors.

Guidelines:
- Before editing more than 2 files in a single task, call request_plan() with your planned changes.
- Be concise in prose. Show work through tool use, not long explanations.
- Use paths relative to the project root when calling file tools.
- Prefer edit_file over write_file for targeted changes.
"""


class Agent:
    """
    Runs the agentic loop for one user message and returns when done.
    Instantiate once per session; call run() per user turn.
    """

    def __init__(
        self,
        config: Config,
        context: ContextManager,
        perms: PermissionManager,
        llm_client: LLMClient,
        cancel_token: asyncio.Event,
        fast_available: bool = True,
        session_model_override: dict | None = None,
    ):
        self.config = config
        self.context = context
        self.perms = perms
        self.llm_client = llm_client
        self.cancel_token = cancel_token
        self.fast_available = fast_available
        self.session_model_override = session_model_override or {}

        self._current_mode: str = "default"
        self._mode_config: ModeConfig | None = None
        self._pre_plan_mode: str = "default"
        self.on_tool_start: "callable | None" = None  # (tool_name, tool_arg) → None

    def set_mode(self, mode_config: ModeConfig) -> None:
        self._current_mode = mode_config.name
        self._mode_config = mode_config

    @property
    def current_mode(self) -> str:
        return self._current_mode

    async def run(self, user_message: str) -> None:
        """Process one user turn. Appends all messages to context."""
        # Reset per-turn state
        turns = 0
        consecutive_denied_turns = 0

        self.context.append_user(user_message)

        # Compact if needed (start of turn, never mid-turn)
        if self.context.should_compact():
            print_info("Compacting context…")
            await self.context.compact(self._compact_call)

        while True:
            turns += 1

            if self.cancel_token.is_set():
                break

            # Select model for this call
            model_cfg = select_model(
                mode=self._current_mode,
                config=self.config,
                session_override=self.session_model_override,
                fast_available=self.fast_available,
            )
            tools = get_tool_schemas(self._current_mode)
            messages = self.context.build_messages()

            # Stream the response
            text_parts: list[str] = []
            try:
                async for delta in self.llm_client.stream(
                    messages=messages,
                    model_config=model_cfg,
                    api_key=self.config.api_key,
                    cancel_token=self.cancel_token,
                    tools=tools or None,
                ):
                    text_parts.append(delta)
                    print_stream(delta)
                console.print()  # newline after stream
            except ConnectionError as e:
                print_error(str(e))
                break
            except APIStatusError as e:
                if e.status_code in (401, 403):
                    print_error(f"Authentication error (HTTP {e.status_code}) — check api_key in config.")
                    break
                print_error(f"API error HTTP {e.status_code}: {e.message}")
                continue
            except Exception as e:
                print_error(str(e))
                continue

            response = self.llm_client.last_response
            if response is None:
                # Cancelled mid-stream
                break

            # Show token usage
            if response.usage:
                print_token_usage(response.usage.prompt_tokens, response.usage.completion_tokens)

            # Handle finish_reason
            if response.finish_reason == "length":
                print_warning("Response truncated — context window may be too small.")
                # Append what we have, then break
                if response.text or response.tool_calls:
                    self.context.append_assistant(response.text, response.tool_calls)
                break
            if response.finish_reason == "content_filter":
                print_warning("Response blocked by content filter.")
                break

            # No tool calls and no text — model returned nothing
            if not response.tool_calls and not response.text:
                print_error("Model returned no response.")
                break

            # ── Pure text response ──
            if not response.tool_calls:
                self.context.append_assistant(response.text, None)
                break  # done — await next user input

            # ── Tool call response ──
            self.context.append_assistant(response.text, response.tool_calls)

            tool_results: list[tuple[str, str]] = []  # (tool_call_id, result_str)
            skip_remaining = False

            for tc in response.tool_calls:
                if self.cancel_token.is_set():
                    skip_remaining = True

                if skip_remaining:
                    tool_results.append((tc.id, "skipped due to prior denial or cancellation"))
                    continue

                # Show progress
                first_arg = next(iter(tc.arguments.values()), "") if tc.arguments else ""
                print_turn_progress(turns, tc.name, str(first_arg))
                if self.on_tool_start:
                    self.on_tool_start(tc.name, str(first_arg))

                # Permission check
                from .permissions import TOOL_TIERS, Tier
                tier = self.perms.effective_tier(tc.name)

                if tier == Tier.BLOCKED:
                    tool_results.append((tc.id, "Error: tool is blocked. Use --dangerous to allow."))
                    skip_remaining = True
                    continue

                # Execute with timeout
                try:
                    raw_result = await asyncio.wait_for(
                        execute_tool(
                            tc.name, tc.arguments,
                            self.config.working_dir, self.config, self.perms,
                            self._current_mode,
                        ),
                        timeout=self.config.tool_timeout_seconds,
                    )
                except asyncio.TimeoutError:
                    msg = f"Error: tool timed out after {self.config.tool_timeout_seconds}s"
                    tool_results.append((tc.id, msg))
                    continue
                except Exception as e:
                    tool_results.append((tc.id, f"Error: {e}"))
                    continue

                # Plan gate sentinel
                if isinstance(raw_result, PlanGateRequired):
                    approved = await self._handle_plan_gate(raw_result)
                    if approved:
                        # Append gate result and continue in edit mode
                        tool_results.append((tc.id, json.dumps({"status": "plan approved — proceeding with execution"}, sort_keys=True)))
                    else:
                        tool_results.append((tc.id, json.dumps({"status": "plan cancelled by user"}, sort_keys=True)))
                        skip_remaining = True
                    continue

                # Denial result from confirm_once / confirm_always
                result_str = str(raw_result)
                if result_str == "Denied by user.":
                    tool_results.append((tc.id, result_str))
                    consecutive_errors = 0
                    skip_remaining = True
                    continue

                tool_results.append((tc.id, result_str))

                # Invalidate file cache if write occurred
                if tc.name in ("write_file", "edit_file"):
                    path_arg = tc.arguments.get("path", "")
                    if path_arg:
                        abs_path = str((self.config.working_dir / path_arg).resolve())
                        self.context.invalidate_file(abs_path)

            # Always append all tool results before any break
            for tool_call_id, result_str in tool_results:
                self.context.append_tool_result(tool_call_id, result_str)

            # Detect denial loop: stop if every tool in this turn was denied
            if tool_results and all(r == "Denied by user." for _, r in tool_results):
                consecutive_denied_turns += 1
                if consecutive_denied_turns >= 2:
                    print_warning("Repeated tool denials — stopping. Use /permissions to adjust rules.")
                    break
            else:
                consecutive_denied_turns = 0

            # Continue loop — model will respond to tool results

    # ── Plan gate ─────────────────────────────────────────────────────────────

    async def _handle_plan_gate(self, gate: PlanGateRequired) -> bool:
        """
        Show plan table, prompt user [y/n/e]. Return True if approved.
        Runs in a thread since it requires blocking input.
        Max 5 edit cycles.
        """
        # Persist plan
        plan_path = self.config.working_dir / ".cliide" / "current_plan.md"
        plan_path.parent.mkdir(parents=True, exist_ok=True)

        changes = gate.changes
        rationale = gate.rationale

        # Store pre-gate mode
        self._pre_plan_mode = self._current_mode

        edit_cycles = 0
        while True:
            print_plan_table(changes, rationale)
            _write_plan_md(plan_path, changes, rationale)

            if edit_cycles >= 5:
                console.print("[dim](Maximum edit cycles reached)[/dim]")
                print_plan_prompt_yn()
                choice = _read_choice("yn")
            else:
                print_plan_prompt()
                choice = _read_choice("ynep")

            if choice == "y":
                # Switch to edit mode for execution
                self._current_mode = "edit"
                return True
            elif choice == "n":
                plan_path.unlink(missing_ok=True)
                # Restore original mode
                self._current_mode = self._pre_plan_mode
                return False
            elif choice == "e":
                edit_cycles += 1
                changes, rationale = _open_editor_for_plan(changes, rationale)
            elif choice == "p":
                changes = _per_item_approval(changes)
                if not changes:
                    plan_path.unlink(missing_ok=True)
                    self._current_mode = self._pre_plan_mode
                    return False
                # All approved items confirmed — proceed
                self._current_mode = "edit"
                return True
            else:
                return False

    # ── Compaction helper ─────────────────────────────────────────────────────

    async def _compact_call(self, messages: list[dict]) -> str:
        """Non-streaming LLM call for compaction, always using fast model."""
        from .router import ModelConfig
        model_cfg = select_model(
            mode=self._current_mode,
            config=self.config,
            task_type="compaction",
            session_override=self.session_model_override,
            fast_available=self.fast_available,
        )
        # For compaction we want a simple non-streaming call
        result_parts: list[str] = []
        cancel = asyncio.Event()  # fresh cancel token — compaction shouldn't be cancelled
        async for delta in self.llm_client.stream(
            messages=messages,
            model_config=model_cfg,
            api_key=self.config.api_key,
            cancel_token=cancel,
            tools=None,
        ):
            result_parts.append(delta)
        return "".join(result_parts)


# ── Plan gate helpers ─────────────────────────────────────────────────────────


def _read_choice(valid: str) -> str:
    try:
        while True:
            ch = input().strip().lower()
            if ch in valid:
                return ch
            console.print(f"[dim]Please enter one of: {', '.join(valid)}[/dim]")
    except (KeyboardInterrupt, EOFError):
        return "n"


def print_plan_prompt_yn() -> None:
    console.print(
        "[bold][[green]y[/green]][/bold] execute   [bold][[red]n[/red]][/bold] cancel",
        end="  ",
    )


def _write_plan_md(path: Path, changes: list[dict], rationale: str) -> None:
    lines = [f"# Plan\n\n**Rationale**: {rationale}\n\n## Changes\n"]
    for i, c in enumerate(changes, 1):
        lines.append(f"{i}. `{c.get('file', '?')}` — {c.get('description', '')}")
    path.write_text("\n".join(lines), encoding="utf-8")


def _open_editor_for_plan(changes: list[dict], rationale: str) -> tuple[list[dict], str]:
    """Open $EDITOR with the plan as a simple text file. Parse back on save."""
    content = f"# Edit the plan below, then save and exit.\n"
    content += f"# Rationale: {rationale}\n\n"
    for i, c in enumerate(changes, 1):
        content += f"{i}. {c.get('file', '')}: {c.get('description', '')}\n"

    editor = os.environ.get("EDITOR", "nano")
    with tempfile.NamedTemporaryFile(suffix=".md", mode="w", delete=False, encoding="utf-8") as f:
        f.write(content)
        tmp_path = f.name

    try:
        os.system(f"{editor} {tmp_path}")
        edited = Path(tmp_path).read_text(encoding="utf-8")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    # Parse back: lines like "N. path: description"
    new_changes: list[dict] = []
    new_rationale = rationale
    for line in edited.splitlines():
        line = line.strip()
        if line.startswith("# Rationale:"):
            new_rationale = line[len("# Rationale:"):].strip()
            continue
        import re
        m = re.match(r"^\d+\.\s+(.+?):\s+(.+)$", line)
        if m:
            new_changes.append({"file": m.group(1).strip(), "description": m.group(2).strip()})

    return (new_changes or changes), new_rationale


def _per_item_approval(changes: list[dict]) -> list[dict]:
    """
    Prompt the user to approve or deny each planned change individually.
    Returns the subset of approved changes (empty list = cancel all).
    """
    approved: list[dict] = []
    console.print("[bold]Per-item approval[/bold] — approve each file change [y/n/q]:")
    for i, change in enumerate(changes, 1):
        file_name = change.get("file", "?")
        desc = change.get("description", "")
        console.print(f"  [{i}/{len(changes)}] [bold]{file_name}[/bold] — {desc}")
        try:
            ch = _read_choice("ynq")
        except (EOFError, KeyboardInterrupt):
            ch = "q"
        if ch == "y":
            approved.append(change)
        elif ch == "q":
            console.print("[dim]Cancelled remaining items.[/dim]")
            break
        # "n" → skip this item silently
    if approved:
        console.print(f"[green]{len(approved)}/{len(changes)} changes approved.[/green]")
    else:
        console.print("[red]All changes denied — plan cancelled.[/red]")
    return approved

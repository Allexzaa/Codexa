"""prompt_toolkit REPL, --print mode, slash command registry, startup."""
from __future__ import annotations

import argparse
import asyncio
import sys
import warnings
from pathlib import Path

import shutil

# Suppress the noisy PyTorch-not-found warning from transformers
warnings.filterwarnings("ignore", message=".*PyTorch was not found.*")
warnings.filterwarnings("ignore", message=".*pt_type_map.*")

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.filters import is_done
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.patch_stdout import patch_stdout as pt_patch_stdout
from rich.console import Console

from .config import Config, load as load_config, validate_dir, display_path, detection_method
from .context import ContextManager, TokenCounter
from .llm_client import LLMClient, validate_models
from .modes import AVAILABLE_MODES, ModeConfig, apply_mode_change, get_mode, get_tool_schemas
from .permissions import PermissionManager
from .render import (
    console, print_error, print_warning, print_info, print_startup,
    print_mode_switch, print_help, MODE_COLORS,
)
from .router import select_model
from .agent import Agent, MAIN_SYSTEM_PROMPT

# ── Slash command registry ─────────────────────────────────────────────────────

COMMANDS: dict[str, str] = {
    "/help":        "Show this help message",
    "/clear":       "Clear conversation history",
    "/compact":     "Manually compact context  [--keep N]",
    "/model":       "Show or switch models  [status | main=... | fast=...]",
    "/mode":        "Switch agent mode  [explore|plan|review|edit|default]",
    "/tools":       "List tools registered in current mode",
    "/memory":      "View or edit AGENT.md",
    "/undo":        "Restore last backup from .cliide/backups/",
    "/plan":        "Explicitly trigger plan-before-execute gate",
    "/show-plan":   "Show last approved plan",
    "/root":        "Show resolved project root and detection method",
    "/paste":       "Open $EDITOR for long-form input",
    "/retry":       "Re-submit the last user message",
    "/permissions": "Manage tool allow/deny rules  [allow|deny|reset <tool> | save]",
}


class SlashCompleter(Completer):
    """Autocomplete slash commands when input starts with '/'."""

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/"):
            return
        word = text.lstrip()
        for cmd, desc in COMMANDS.items():
            if cmd.startswith(word):
                yield Completion(
                    cmd,
                    start_position=-len(word),
                    display=cmd,
                    display_meta=desc,
                )


class REPL:
    def __init__(self, config: Config, agent: Agent, context: ContextManager,
                 perms: "PermissionManager | None" = None):
        self.config = config
        self.agent = agent
        self.context = context
        self.perms = perms
        self._last_user_message: str | None = None
        self._mode: ModeConfig = get_mode("default")
        self._session: PromptSession | None = None
        self._model_override: dict[str, str] = {}
        self._toolbar_status: str = ""   # live tool status shown in toolbar

    def _prompt_text(self) -> HTML:
        """Claude Code-style prompt: full-width separator, then ❯ cursor."""
        mode = self._mode.name
        ctx_pct = self.context.usage_ratio()
        cols = shutil.get_terminal_size((80, 24)).columns
        sep = "─" * cols
        mode_part = "" if mode == "default" else f"  {mode}"
        info = f"{display_path(self.config.working_dir)}{mode_part}  {ctx_pct:.0%}"
        return HTML(
            f"<ansibrightblack>{sep}</ansibrightblack>\n"
            f"<ansibrightblack>{info}</ansibrightblack>\n"
            f"<b><ansigreen>❯</ansigreen></b> "
        )

    async def run(self) -> None:
        """
        Main REPL loop — persistent bottom input like Claude Code.

        Uses prompt_toolkit's patch_stdout so the input box stays pinned at the
        bottom while agent output streams above it. The next prompt starts
        immediately after each submission, so the user can always type.
        """
        history_path = self.config.working_dir / ".cliide" / "history"
        history_path.parent.mkdir(parents=True, exist_ok=True)

        kb = KeyBindings()

        @kb.add("escape", "enter")
        def _newline(event):
            event.current_buffer.insert_text("\n")

        @kb.add("c-p")
        def _command_palette(event):
            """Open command palette overlay (Ctrl+P)."""
            async def _show_palette():
                from prompt_toolkit.shortcuts import radiolist_dialog
                values = [(cmd, f"{cmd}  —  {desc}") for cmd, desc in COMMANDS.items()]
                result = await radiolist_dialog(
                    title="Command Palette",
                    text="Select a command  [Tab/arrows to navigate, Enter to select]:",
                    values=values,
                ).run_async()
                if result:
                    event.app.current_buffer.set_text(result)
                    event.app.current_buffer.cursor_position = len(result)
            asyncio.ensure_future(_show_palette())

        def _bottom_toolbar():
            cols = shutil.get_terminal_size((80, 24)).columns
            sep = "─" * cols
            status = self._toolbar_status
            if status:
                body = (
                    f" {status}"
                    f"  <ansibrightblack>│  esc+enter newline  ctrl+p commands  ctrl+c cancel</ansibrightblack>"
                )
            else:
                body = (
                    " <b>enter</b> submit"
                    "  <b>esc+enter</b> newline"
                    "  <b>ctrl+p</b> commands"
                    "  <b>ctrl+c</b> cancel"
                    "  <b>ctrl+d</b> exit"
                )
            return HTML(f"{sep}\n{body}")

        self._session = PromptSession(
            history=FileHistory(str(history_path)),
            key_bindings=kb,
            enable_open_in_editor=True,
            vi_mode=self.config.vi_mode,
            completer=SlashCompleter(),
            complete_while_typing=True,
            bottom_toolbar=_bottom_toolbar,
        )

        while True:
            try:
                raw_text = await self._session.prompt_async(self._prompt_text())
            except KeyboardInterrupt:
                continue
            except EOFError:
                break

            text = raw_text.strip()
            if not text:
                continue

            # Repaint submitted line with gray background.
            # Prompt has 2 header lines (separator + info) before the input.
            input_lines = raw_text.count("\n") + 1
            total_up = input_lines + 2  # +2 for separator and info lines
            sys.stdout.write(f"\033[{total_up}A\r")
            sys.stdout.write("\033[2K\n")          # clear separator line
            sys.stdout.write("\033[2K\n")          # clear info line
            for i, line in enumerate(raw_text.split("\n")):
                prefix = "❯ " if i == 0 else "  "
                sys.stdout.write(f"\033[2K{prefix}\033[100m{line}\033[0m\n")
            sys.stdout.flush()

            if text.startswith("/"):
                await self._handle_command(text)
                continue

            self._last_user_message = text
            await self._run_agent(text)

    async def _run_agent(self, text: str) -> None:
        cancel_token = asyncio.Event()

        def _on_ctrl_c():
            cancel_token.set()
            print_warning("Interrupted.")

        def _on_tool_start(tool_name: str, tool_arg: str) -> None:
            """Update toolbar status with current tool — visible on next prompt."""
            from .render import _TOOL_VERB
            verb = _TOOL_VERB.get(tool_name, tool_name)
            arg = tool_arg[:60] + "…" if len(tool_arg) > 60 else tool_arg
            self._toolbar_status = f"<b>{verb.strip()}</b>  <ansibrightblack>{arg}</ansibrightblack>"

        loop = asyncio.get_event_loop()
        loop.add_signal_handler(__import__("signal").SIGINT, _on_ctrl_c)
        try:
            self.agent.cancel_token = cancel_token
            self.agent.on_tool_start = _on_tool_start
            await self.agent.run(text)
        finally:
            self._toolbar_status = ""
            loop.remove_signal_handler(__import__("signal").SIGINT)

    async def _handle_command(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        cmd = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""

        if cmd == "/help":
            print_help(COMMANDS)

        elif cmd == "/clear":
            self.context._messages.clear()
            print_info("History cleared.")

        elif cmd == "/compact":
            keep = None
            if "--keep" in args:
                try:
                    keep = int(args.split("--keep")[1].strip().split()[0])
                except (ValueError, IndexError):
                    pass
            if keep is not None:
                old = self.context._keep_turns
                self.context._keep_turns = keep
            print_info("Compacting context…")
            await self.context.compact(self.agent._compact_call)
            if keep is not None:
                self.context._keep_turns = old
            print_info("Done.")

        elif cmd == "/model":
            await self._handle_model(args)

        elif cmd == "/mode":
            await self._handle_mode(args.strip())

        elif cmd == "/tools":
            mode_name = self._mode.name
            schemas = get_tool_schemas(mode_name)
            names = [s["function"]["name"] for s in schemas]
            console.print(f"[bold]Tools in {mode_name} mode:[/bold] " + ", ".join(names))

        elif cmd == "/memory":
            await self._handle_memory()

        elif cmd == "/undo":
            _handle_undo(self.config.working_dir)

        elif cmd == "/plan":
            if args:
                # Treat the argument as a user message in plan mode
                original_mode = self._mode.name
                await self._switch_mode("plan")
                await self._run_agent(args)
                await self._switch_mode(original_mode)
            else:
                print_info("Usage: /plan <description>")

        elif cmd == "/show-plan":
            plan_path = self.config.working_dir / ".cliide" / "current_plan.md"
            if plan_path.exists():
                console.print(plan_path.read_text(encoding="utf-8"))
            else:
                print_info("No plan found.")

        elif cmd == "/root":
            det = detection_method(self.config.working_dir)
            console.print(
                f"Project root: [bold]{display_path(self.config.working_dir)}[/bold] "
                f"[dim]({det})[/dim]"
            )

        elif cmd == "/paste":
            import os, tempfile
            editor = os.environ.get("EDITOR", "nano")
            with tempfile.NamedTemporaryFile(suffix=".md", mode="w", delete=False) as f:
                tmp = f.name
            os.system(f"{editor} {tmp}")
            content = Path(tmp).read_text(encoding="utf-8").strip()
            Path(tmp).unlink(missing_ok=True)
            if content:
                self._last_user_message = content
                await self._run_agent(content)

        elif cmd == "/retry":
            if self._last_user_message:
                await self._run_agent(self._last_user_message)
            else:
                print_info("No previous message to retry.")

        elif cmd == "/permissions":
            await self._handle_permissions(args.strip())

        else:
            print_error(f"Unknown command: {cmd}. Type /help for commands.")

    async def _handle_mode(self, arg: str) -> None:
        if not arg:
            available = ", ".join(AVAILABLE_MODES)
            console.print(
                f"Current: [bold]{self._mode.name}[/bold] | "
                f"Available: {available}"
            )
            return
        await self._switch_mode(arg)

    async def _switch_mode(self, new_mode: str) -> None:
        if new_mode not in AVAILABLE_MODES:
            print_error(f"Unknown mode '{new_mode}'. Available: {', '.join(AVAILABLE_MODES)}")
            return

        new_cfg = apply_mode_change(
            new_mode=new_mode,
            current_mode=self._mode.name,
            on_registry_change=lambda _: None,
            on_prompt_change=lambda _m, _c: None,
        )
        self._mode = new_cfg
        self.agent.set_mode(new_cfg)
        # Update system prompt header
        agent_md = _load_agent_md(self.config.working_dir)
        self.context.set_system_prompt(MAIN_SYSTEM_PROMPT, new_cfg.system_header, agent_md)

    async def _handle_model(self, args: str) -> None:
        if not args or args == "status":
            mc_main = select_model("default", self.config, session_override=self._model_override)
            mc_fast = select_model("explore", self.config, session_override=self._model_override)
            console.print(f"  main  {mc_main.name}  ({mc_main.base_url})")
            console.print(f"  fast  {mc_fast.name}  ({mc_fast.base_url})")
        else:
            # Parse key=value pairs
            for pair in args.split():
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    if k in ("main", "fast"):
                        self._model_override[k] = v
                        self.agent.session_model_override = self._model_override
                        print_info(f"Set {k} model to {v} for this session.")

    async def _handle_permissions(self, args: str) -> None:
        from rich.table import Table
        if not self.perms:
            print_info("Permission manager not available.")
            return

        parts = args.split()

        # /permissions save — write session rules to config.toml
        if parts and parts[0] == "save":
            _save_permission_rules(self.config, self.perms)
            return

        # /permissions allow|deny|reset <tool>
        if len(parts) == 2 and parts[0] in ("allow", "deny", "reset"):
            action, tool = parts[0], parts[1]
            from .permissions import TOOL_TIERS
            if tool not in TOOL_TIERS:
                print_error(f"Unknown tool '{tool}'. Available: {', '.join(TOOL_TIERS)}")
                return
            self.perms.set_session_rule(tool, action)
            effective = self.perms.effective_tier(tool).value
            print_info(f"Set {tool} → {action}  (effective tier: {effective})")
            return

        # /permissions — show table
        from .permissions import TOOL_TIERS
        table = Table(title="Tool Permissions", show_lines=False)
        table.add_column("Tool", style="bold")
        table.add_column("Default", style="dim")
        table.add_column("Config", style="cyan")
        table.add_column("Session", style="yellow")
        table.add_column("Effective", style="bold")

        tier_style = {
            "auto": "green",
            "confirm_once": "yellow",
            "confirm_always": "magenta",
            "blocked": "red",
        }
        for row in self.perms.all_rules():
            effective = row["effective"]
            style = tier_style.get(effective, "white")
            table.add_row(
                row["tool"],
                row["default"],
                row["config"] or "—",
                row["session"] or "—",
                f"[{style}]{effective}[/{style}]",
            )
        console.print(table)
        console.print(
            "[dim]Usage: /permissions allow|deny|reset <tool>  |  /permissions save[/dim]"
        )

    async def _handle_memory(self) -> None:
        import os
        agent_md_path = self.config.working_dir / "AGENT.md"
        editor = os.environ.get("EDITOR", "nano")
        os.system(f"{editor} {agent_md_path}")
        # Reload
        agent_md = _load_agent_md(self.config.working_dir)
        self.context.set_system_prompt(MAIN_SYSTEM_PROMPT, self._mode.system_header, agent_md)
        print_info("AGENT.md reloaded.")


# ── Cache-priming warmup ───────────────────────────────────────────────────────

async def _warmup_cache(
    llm: "LLMClient",
    model_name: str,
    base_url: str,
    api_key: str,
    messages: list[dict],
    tools: list[dict] | None,
) -> None:
    """
    Fire a minimal request to pre-populate the server KV cache with the
    static prefix (system prompt + tool schemas + AGENT.md).
    Runs in background — failures are suppressed silently.
    """
    from .router import ModelConfig
    warmup_cfg = ModelConfig(name=model_name, base_url=base_url, max_tokens=1)
    warmup_messages = messages + [{"role": "user", "content": " "}]
    cancel = asyncio.Event()
    try:
        async for _ in llm.stream(
            messages=warmup_messages,
            model_config=warmup_cfg,
            api_key=api_key,
            cancel_token=cancel,
            tools=tools,
        ):
            pass
    except Exception:
        pass  # warmup failure never blocks startup


# ── Helpers ───────────────────────────────────────────────────────────────────

def _save_permission_rules(config: "Config", perms: "PermissionManager") -> None:
    """Persist session allow/deny rules into config.toml [permissions] section."""
    from .config import CONFIG_PATH
    import re

    # Merge session rules into config lists
    allow = sorted(set(config.allow_tools) | perms._session_allow - perms._session_deny)
    deny  = sorted(set(config.deny_tools)  | perms._session_deny  - perms._session_allow)

    config_path = CONFIG_PATH
    try:
        existing = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
        # Remove existing [permissions] block
        existing = re.sub(r"\[permissions\][^\[]*", "", existing, flags=re.DOTALL).strip()
        block = "\n\n[permissions]\n"
        if allow:
            block += f"allow = {allow}\n"
        if deny:
            block += f"deny  = {deny}\n"
        config_path.write_text(existing + block, encoding="utf-8")
        config.allow_tools = allow
        config.deny_tools  = deny
        print_info(f"Saved permission rules to {config_path}")
    except OSError as e:
        print_error(f"Could not save permissions: {e}")


def _load_agent_md(working_dir: Path) -> str:
    path = working_dir / "AGENT.md"
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace")
    return ""


def _handle_undo(working_dir: Path) -> None:
    import re, shutil
    backups_dir = working_dir / ".cliide" / "backups"
    if not backups_dir.exists():
        print_info("No backups found.")
        return
    bak_files = sorted(backups_dir.rglob("*.bak"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not bak_files:
        print_info("No backup files found.")
        return

    # Show up to 10 recent backups for the user to pick from
    shown = bak_files[:10]
    console.print("[bold]Recent backups:[/bold]")
    for i, bak in enumerate(shown, 1):
        rel = bak.relative_to(backups_dir)
        parts = rel.parts
        name = parts[-1]
        m = re.match(r"^(.+)\.\d{4}-\d{2}-\d{2}T(.+)\.bak$", name)
        if m:
            orig_name = m.group(1)
            ts = m.group(2).replace("T", " ")
        else:
            orig_name = name.replace(".bak", "")
            ts = ""
        orig_rel = str(Path(*parts[:-1]) / orig_name) if len(parts) > 1 else orig_name
        console.print(f"  [{i}] {orig_rel}  [dim]{ts}[/dim]")

    console.print(f"  [Enter] restore most recent, [q] cancel")
    try:
        choice = input("> ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return

    if choice in ("q", ""):
        if choice == "q":
            print_info("Cancelled.")
            return
        selected = shown[0]  # Enter = most recent
    else:
        try:
            idx = int(choice) - 1
            if not (0 <= idx < len(shown)):
                print_error(f"Invalid choice: {choice}")
                return
            selected = shown[idx]
        except ValueError:
            print_error(f"Invalid choice: {choice}")
            return

    # Reconstruct original path
    rel = selected.relative_to(backups_dir)
    parts = rel.parts
    name = parts[-1]
    m = re.match(r"^(.+)\.\d{4}-\d{2}-\d{2}T.+\.bak$", name)
    original_name = m.group(1) if m else name.replace(".bak", "")
    original_path = working_dir / Path(*parts[:-1]) / original_name
    try:
        shutil.copy2(selected, original_path)
        print_info(f"Restored {original_path.relative_to(working_dir)} from backup.")
    except Exception as e:
        print_error(f"Undo failed: {e}")


# ── Entry points ──────────────────────────────────────────────────────────────

def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cliide", description="Terminal coding agent")
    p.add_argument("--dir", metavar="PATH", help="Project root (default: auto-detect)")
    p.add_argument("--print", dest="print_mode", action="store_true",
                   help="Non-interactive mode — read prompt, write response, exit")
    p.add_argument("--prompt", metavar="TEXT", help="Prompt for --print mode")
    p.add_argument("--file", metavar="PATH", action="append", dest="files",
                   help="Prepend file as code block to prompt (multiple allowed)")
    p.add_argument("--resume", action="store_true", help="Load previous session history")
    p.add_argument("--max-turns", type=int, metavar="N", help="Override max turns")
    p.add_argument("--dangerous", action="store_true", help="Allow destructive commands (still confirms)")
    p.add_argument("--mode", choices=AVAILABLE_MODES, default="default", help="Starting mode")
    return p


def main() -> None:
    parser = _build_argparser()
    args = parser.parse_args()

    # Load config
    working_dir = validate_dir(Path(args.dir)) if args.dir else None
    config = load_config(working_dir=working_dir)
    if args.dangerous:
        config.dangerous_mode = True

    asyncio.run(_async_main(config, args))


async def _async_main(config: Config, args) -> None:
    # Health check (non-blocking)
    main_ok, fast_ok = await validate_models(
        config.main_url, config.main, config.fast_url, config.fast,
        config.api_key, timeout=3,
    )

    if not fast_ok:
        print_warning(f"Fast model unreachable ({config.fast_url}) — falling back to main for all calls.")

    # Startup banner
    print_startup(
        working_dir_display=display_path(config.working_dir),
        detection=detection_method(config.working_dir),
        main_model=config.main,
        main_ok=main_ok,
        fast_model=config.fast,
        fast_ok=fast_ok,
    )

    # Build components
    token_counter = TokenCounter(config.main)
    history_path = (config.working_dir / ".cliide" / "history.jsonl") if args.resume else None
    context = ContextManager(
        token_counter=token_counter,
        context_window=config.context_window,
        compaction_keep_turns=config.compaction_keep_turns,
        compaction_threshold=config.compaction_threshold,
        history_path=history_path,
    )

    if args.resume and history_path:
        context.load_history()

    agent_md = _load_agent_md(config.working_dir)
    initial_mode = get_mode(args.mode)
    context.set_system_prompt(MAIN_SYSTEM_PROMPT, initial_mode.system_header, agent_md)

    perms = PermissionManager(
        dangerous_mode=config.dangerous_mode,
        allow_tools=config.allow_tools,
        deny_tools=config.deny_tools,
    )
    llm = LLMClient(
        connect_timeout=config.connect,
        first_token_timeout=config.first_token,
        stream_timeout=config.stream,
    )
    cancel_token = asyncio.Event()

    agent = Agent(
        config=config,
        context=context,
        perms=perms,
        llm_client=llm,
        cancel_token=cancel_token,
        fast_available=fast_ok,
    )
    agent.set_mode(initial_mode)
    if args.max_turns:
        initial_mode.max_turns = args.max_turns  # session override

    # ── Cache-priming warmup (background) ─────────────────────────────────────
    # Pre-populates the server KV cache with the static prefix so the first
    # real request gets ~0ms TTFT from cache hits on system + tools + AGENT.md.
    if main_ok:
        warmup_messages = context.build_messages()  # system + agent.md only (no history yet)
        warmup_tools = get_tool_schemas("default") or None
        asyncio.create_task(
            _warmup_cache(
                llm,
                config.main,
                config.main_url,
                config.api_key,
                warmup_messages,
                warmup_tools,
            )
        )

    # ── --print mode ──────────────────────────────────────────────────────────
    if args.print_mode:
        prompt_parts: list[str] = []
        if args.files:
            for fpath in args.files:
                p = Path(fpath)
                try:
                    content = p.read_text(encoding="utf-8", errors="replace")
                    prompt_parts.append(f"```{p.suffix.lstrip('.')}\n# {p.name}\n{content}\n```")
                except OSError as e:
                    print_error(f"Could not read --file {fpath}: {e}")
                    sys.exit(2)

        if args.prompt:
            prompt_parts.append(args.prompt)
        elif not sys.stdin.isatty():
            prompt_parts.append(sys.stdin.read().strip())

        if not prompt_parts:
            print_error("--print mode requires --prompt or stdin input.")
            sys.exit(1)

        user_message = "\n\n".join(prompt_parts)
        try:
            await agent.run(user_message)
        except ConnectionError as e:
            print_error(str(e))
            sys.exit(1)
        except Exception as e:
            print_error(f"Tool failure: {e}")
            sys.exit(2)
        return

    # ── Interactive REPL ──────────────────────────────────────────────────────
    repl = REPL(config=config, agent=agent, context=context, perms=perms)
    await repl.run()

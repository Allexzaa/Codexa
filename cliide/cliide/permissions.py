"""Three-tier permission system with confirm-once session memory."""
from __future__ import annotations

import difflib
import re
from enum import Enum
from pathlib import Path

from .render import console


class Tier(str, Enum):
    AUTO = "auto"
    CONFIRM_ONCE = "confirm_once"
    CONFIRM_ALWAYS = "confirm_always"
    BLOCKED = "blocked"


# Tools → default tier
TOOL_TIERS: dict[str, Tier] = {
    "read_file":    Tier.AUTO,
    "glob":         Tier.AUTO,
    "grep":         Tier.AUTO,
    "list_dir":     Tier.AUTO,
    "web_fetch":    Tier.AUTO,
    "request_plan": Tier.AUTO,
    "write_file":   Tier.CONFIRM_ONCE,
    "edit_file":    Tier.CONFIRM_ONCE,
    "bash":         Tier.CONFIRM_ALWAYS,
}

# Patterns blocked in bash commands (regex, applied to full command string)
DESTRUCTIVE_PATTERNS: list[re.Pattern] = [
    re.compile(r"\brm\s+-[^\s]*r[^\s]*\s+/"),   # rm -rf /...
    re.compile(r"\brm\s+-rf\b"),
    re.compile(r"\bcurl\b.+\|\s*(bash|sh)\b"),
    re.compile(r"\bwget\b.+\|\s*(ba?sh)\b"),
    re.compile(r"\bchmod\s+777\b"),
    re.compile(r"\bchown\s+-R\b"),
    re.compile(r"\bdd\s+if="),
    re.compile(r"\bmkfs\b"),
    re.compile(r"\bfdisk\b"),
    re.compile(r":\(\)\{:\|:&\};:"),             # fork bomb
]


class PermissionManager:
    """
    Manages tool execution permissions.

    confirm_once_paths: set of confirmed absolute path strings (in-memory, session-scoped)
    session_rules: per-session overrides set via /permissions command
    """

    def __init__(
        self,
        dangerous_mode: bool = False,
        allow_tools: list[str] | None = None,
        deny_tools: list[str] | None = None,
    ):
        self._dangerous_mode = dangerous_mode
        self._confirm_once_paths: set[str] = set()
        # Config-level rules (loaded from config.toml)
        self._config_allow: set[str] = set(allow_tools or [])
        self._config_deny: set[str] = set(deny_tools or [])
        # Session-level overrides (set via /permissions command, not persisted)
        self._session_allow: set[str] = set()
        self._session_deny: set[str] = set()

    def effective_tier(self, tool_name: str) -> Tier:
        # Session overrides take priority over config, which takes priority over defaults
        if tool_name in self._session_deny or tool_name in self._config_deny:
            return Tier.BLOCKED if not self._dangerous_mode else Tier.CONFIRM_ALWAYS
        if tool_name in self._session_allow or tool_name in self._config_allow:
            return Tier.AUTO
        tier = TOOL_TIERS.get(tool_name, Tier.CONFIRM_ALWAYS)
        if tier == Tier.BLOCKED and self._dangerous_mode:
            return Tier.CONFIRM_ALWAYS
        return tier

    def set_session_rule(self, tool_name: str, action: str) -> None:
        """Set a session-level rule: action is 'allow', 'deny', or 'reset'."""
        self._session_allow.discard(tool_name)
        self._session_deny.discard(tool_name)
        if action == "allow":
            self._session_allow.add(tool_name)
        elif action == "deny":
            self._session_deny.add(tool_name)
        # 'reset' just clears both (already done above)

    def all_rules(self) -> list[dict]:
        """Return a list of rule dicts for display."""
        rows = []
        for tool, default_tier in sorted(TOOL_TIERS.items()):
            session = None
            if tool in self._session_deny:
                session = "deny"
            elif tool in self._session_allow:
                session = "allow"
            config = None
            if tool in self._config_deny:
                config = "deny"
            elif tool in self._config_allow:
                config = "allow"
            rows.append({
                "tool": tool,
                "default": default_tier.value,
                "config": config,
                "session": session,
                "effective": self.effective_tier(tool).value,
            })
        return rows

    def check_bash(self, command: str) -> str | None:
        """
        Check bash command against destructive blocklist.
        Returns an error string if blocked, None if allowed.
        --dangerous downgrades to CONFIRM_ALWAYS (handled by effective_tier),
        so this check only runs when not in dangerous mode.
        """
        if self._dangerous_mode:
            return None
        for pattern in DESTRUCTIVE_PATTERNS:
            if pattern.search(command):
                return (
                    f"Command blocked — matches destructive pattern `{pattern.pattern}`.\n"
                    f"Use --dangerous to allow destructive commands (still requires confirmation)."
                )
        return None

    def request_confirm_once(self, tool_name: str, abs_path: str, diff_lines: list[str]) -> bool:
        """
        For confirm-once tools. If already confirmed for this path, return True immediately.
        Otherwise show collapsed diff and prompt. [v] expands to full diff.
        """
        if abs_path in self._confirm_once_paths:
            return True

        from .render import print_diff_collapsed, print_diff
        if diff_lines:
            print_diff_collapsed(diff_lines, abs_path)

        while True:
            answer = _prompt_choice(
                f"[y] Yes  [a] Always  [n] No  [d] Never  [v] View full diff: "
            )
            if answer == "v":
                print_diff(diff_lines, abs_path)
                continue
            break

        if answer in ("y", "a"):
            self._confirm_once_paths.add(abs_path)
            if answer == "a":
                self.set_session_rule(tool_name, "allow")
            return True
        if answer == "d":
            self.set_session_rule(tool_name, "deny")
        return False

    def request_confirm_always(self, tool_name: str, display: str) -> bool:
        """For confirm-always tools. Prompt every time, with session-allow/deny options."""
        console.print(f"[bold yellow]Run[/bold yellow] {tool_name}: [dim]{display}[/dim]")
        answer = _prompt_choice(
            "Execute? [y] Yes  [a] Always this session  [n] No  [d] Never this session: "
        )
        if answer == "a":
            self.set_session_rule(tool_name, "allow")
            return True
        if answer == "d":
            self.set_session_rule(tool_name, "deny")
            return False
        return answer == "y"

    def confirmed_paths(self) -> frozenset[str]:
        return frozenset(self._confirm_once_paths)


def _prompt_choice(prompt: str) -> str:
    """Prompt user and return one of: 'y', 'a', 'n', 'd', 'v'. Defaults to 'n' on empty/cancel."""
    try:
        answer = input(prompt).strip().lower()
        if answer in ("y", "yes"):
            return "y"
        if answer in ("a", "always"):
            return "a"
        if answer in ("d", "never"):
            return "d"
        if answer in ("v", "view"):
            return "v"
        return "n"
    except (KeyboardInterrupt, EOFError):
        return "n"


def make_diff(original: str, updated: str, path: str) -> list[str]:
    """Return unified diff lines for a file change."""
    return list(difflib.unified_diff(
        original.splitlines(keepends=True),
        updated.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
    ))


def make_new_file_diff(content: str, path: str) -> list[str]:
    """Diff for a new file — all lines with + prefix."""
    lines = [f"+{line}" for line in content.splitlines(keepends=True)]
    return [f"--- /dev/null\n", f"+++ b/{path}\n"] + lines

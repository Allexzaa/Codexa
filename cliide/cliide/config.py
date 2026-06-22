"""Load config.toml and detect working_dir."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]

CONFIG_PATH = Path.home() / ".config" / "cliide" / "config.toml"

# Project-root marker files/dirs in priority order (highest first)
_MARKERS = [".cliide", ".git", ".hg", "pyproject.toml", "package.json"]


@dataclass
class InferenceConfig:
    max_tokens: int = 8192
    temperature: float = 0.2


@dataclass
class Config:
    # [server]
    api_key: str = "none"

    # [models]
    main: str = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
    main_url: str = "http://localhost:8000/v1"
    fast: str = "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"
    fast_url: str = "http://localhost:8001/v1"

    # [inference] — global defaults
    temperature: float = 0.2
    context_window: int = 262144  # fallback if vLLM /v1/models unavailable; Qwen3-Coder native 262K

    # [inference.<mode>] max_tokens overrides
    max_tokens: dict[str, int] = field(default_factory=lambda: {
        "default": 8192,
        "edit": 8192,
        "plan": 8192,
        "explore": 512,
        "review": 512,
    })

    # [timeouts]
    connect: int = 8
    first_token: int = 60
    stream: int = 120
    tool_timeout_seconds: int = 30

    # [tools]
    max_file_size_mb: int = 1
    max_bash_output_kb: int = 10
    max_grep_results: int = 200
    max_glob_results: int = 500
    tool_result_max_keep_tokens: int = 500
    dangerous_mode: bool = False

    # [context]
    compaction_keep_turns: int = 5
    compaction_threshold: float = 0.70

    # [ui]
    vi_mode: bool = False

    # [permissions]
    allow_tools: list[str] = field(default_factory=list)  # auto-allow, skip confirmation
    deny_tools: list[str] = field(default_factory=list)   # always block

    # resolved at startup
    working_dir: Path = field(default_factory=Path.cwd)


def load(config_path: Path = CONFIG_PATH, working_dir: Path | None = None) -> Config:
    """Load config from TOML file. Missing keys fall back to dataclass defaults."""
    raw: dict = {}
    if config_path.exists():
        with open(config_path, "rb") as f:
            raw = tomllib.load(f)

    server = raw.get("server", {})
    models = raw.get("models", {})
    inference = raw.get("inference", {})
    timeouts = raw.get("timeouts", {})
    tools_cfg = raw.get("tools", {})
    context_cfg = raw.get("context", {})
    ui_cfg = raw.get("ui", {})
    perms_cfg = raw.get("permissions", {})

    max_tokens: dict[str, int] = {
        "default": inference.get("default", {}).get("max_tokens", 8192),
        "edit":    inference.get("edit",    {}).get("max_tokens", 8192),
        "plan":    inference.get("plan",    {}).get("max_tokens", 8192),
        "explore": inference.get("explore", {}).get("max_tokens", 512),
        "review":  inference.get("review",  {}).get("max_tokens", 512),
    }

    cfg = Config(
        api_key=server.get("api_key", "none"),
        main=models.get("main", Config.main),
        main_url=models.get("main_url", Config.main_url),
        fast=models.get("fast", Config.fast),
        fast_url=models.get("fast_url", Config.fast_url),
        temperature=inference.get("temperature", 0.2),
        context_window=inference.get("context_window", 262144),
        max_tokens=max_tokens,
        connect=timeouts.get("connect", 8),
        first_token=timeouts.get("first_token", 60),
        stream=timeouts.get("stream", 120),
        tool_timeout_seconds=timeouts.get("tool_timeout_seconds", 30),
        max_file_size_mb=tools_cfg.get("max_file_size_mb", 1),
        max_bash_output_kb=tools_cfg.get("max_bash_output_kb", 10),
        max_grep_results=tools_cfg.get("max_grep_results", 200),
        max_glob_results=tools_cfg.get("max_glob_results", 500),
        tool_result_max_keep_tokens=tools_cfg.get("tool_result_max_keep_tokens", 500),
        dangerous_mode=tools_cfg.get("dangerous_mode", False),
        compaction_keep_turns=context_cfg.get("compaction_keep_turns", 5),
        compaction_threshold=context_cfg.get("compaction_threshold", 0.70),
        vi_mode=ui_cfg.get("vi_mode", False),
        allow_tools=perms_cfg.get("allow", []),
        deny_tools=perms_cfg.get("deny", []),
        working_dir=Path.cwd(),  # resolved below
    )

    cfg.working_dir = working_dir if working_dir is not None else _detect_working_dir()
    return cfg


def _detect_working_dir() -> Path:
    """Walk upward from cwd to find the nearest project marker."""
    current = Path.cwd().resolve()
    home = Path.home().resolve()

    candidate = current
    while True:
        for marker in _MARKERS:
            if (candidate / marker).exists():
                return candidate
        parent = candidate.parent
        if parent == candidate:
            # Reached filesystem root
            break
        if candidate == home:
            # Crossed HOME without finding a marker
            break
        candidate = parent

    return current  # fallback to cwd


def validate_dir(path: Path) -> Path:
    """Validate --dir argument: must exist and be a directory."""
    resolved = path.resolve()
    if not resolved.exists():
        sys.exit(f"Error: project root does not exist: {path}")
    if not resolved.is_dir():
        sys.exit(f"Error: project root is not a directory: {path}")
    return resolved


def detection_method(working_dir: Path) -> str:
    """Return a human-readable string explaining how working_dir was detected."""
    for marker in _MARKERS:
        if (working_dir / marker).exists():
            return f"detected via {marker}"
    return "fallback to cwd"


def display_path(path: Path) -> str:
    """Format path for display: ~ substitution, truncate if > 40 chars."""
    home = Path.home()
    try:
        rel = path.relative_to(home)
        display = "~/" + str(rel)
    except ValueError:
        display = str(path)

    if len(display) > 40:
        parts = path.parts
        if len(parts) >= 2:
            display = "~/…/" + "/".join(parts[-2:])
    return display

"""Agent mode definitions — tool registries, model routing, max_turns, prompt style."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .tools import TOOL_SCHEMAS
from .render import MODE_COLORS, MODE_SUMMARIES, print_mode_switch


@dataclass
class ModeConfig:
    name: str
    tools: list[str]          # tool names registered in this mode
    model_key: str            # "main" or "fast"
    system_header: str        # one-line system prompt prefix
    prompt_color: str         # rich color name


MODES: dict[str, ModeConfig] = {
    "default": ModeConfig(
        name="default",
        tools=list(TOOL_SCHEMAS.keys()),
        model_key="main",
        system_header="",
        prompt_color="white",
    ),
    "explore": ModeConfig(
        name="explore",
        tools=["read_file", "glob", "grep", "list_dir", "web_fetch"],
        model_key="fast",
        system_header="Read-only analysis mode. Use list_dir first, then read key files (pyproject.toml, package.json, README). When glob returns files, read them — do not keep globbing.",
        prompt_color="cyan",
    ),
    "plan": ModeConfig(
        name="plan",
        tools=["read_file", "glob", "grep", "list_dir"],
        model_key="main",
        system_header="Produce a numbered implementation plan only. Do not execute.",
        prompt_color="yellow",
    ),
    "review": ModeConfig(
        name="review",
        tools=["read_file", "glob", "grep", "list_dir"],
        model_key="fast",
        system_header="Code review mode. Read files first, then identify issues. Do not suggest changes — report only.",
        prompt_color="blue",
    ),
    "edit": ModeConfig(
        name="edit",
        tools=list(TOOL_SCHEMAS.keys()),
        model_key="main",
        system_header="File editing mode. Apply changes precisely.",
        prompt_color="green",
    ),
}

AVAILABLE_MODES = list(MODES.keys())


def get_mode(name: str) -> ModeConfig:
    if name not in MODES:
        raise ValueError(f"Unknown mode '{name}'. Available: {', '.join(AVAILABLE_MODES)}")
    return MODES[name]


def get_tool_schemas(mode_name: str) -> list[dict]:
    """Return the OpenAI tool schema list for the given mode."""
    mode = MODES.get(mode_name, MODES["default"])
    return [TOOL_SCHEMAS[t] for t in mode.tools if t in TOOL_SCHEMAS]


def apply_mode_change(
    new_mode: str,
    current_mode: str,
    on_registry_change: Callable[[list[dict]], None],
    on_prompt_change: Callable[[str, str], None],
) -> ModeConfig:
    """
    Execute the on_mode_change sequence:
    1. Update tool registry
    2. (model routing updated by caller via select_model)
    3. Update system prompt header (handled in context.py / agent.py)
    4. Update max_turns (returned in ModeConfig)
    5. Redraw REPL prompt

    Returns the new ModeConfig.
    """
    if new_mode == current_mode:
        from .render import console
        console.print(f"Already in {new_mode} mode.")
        return get_mode(current_mode)

    mode = get_mode(new_mode)
    schemas = get_tool_schemas(new_mode)

    on_registry_change(schemas)
    print_mode_switch(new_mode)
    on_prompt_change(new_mode, mode.prompt_color)

    return mode

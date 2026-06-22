"""Model router — pure function, no side effects."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .config import Config

TaskType = Literal["codegen", "search", "planning", "review", "qa", "compaction", "sub_agent"]

# task_types that always override mode-based routing
_FAST_TASK_TYPES = {"compaction", "sub_agent"}

# mode → model key
_MODE_MODEL: dict[str, str] = {
    "default": "main",
    "edit":    "main",
    "plan":    "main",
    "explore": "fast",
    "review":  "fast",
}


@dataclass
class ModelConfig:
    name: str
    base_url: str
    max_tokens: int


def select_model(
    mode: str,
    config: Config,
    task_type: TaskType | None = None,
    session_override: dict[str, str] | None = None,
    fast_available: bool = True,
) -> ModelConfig:
    """
    Select the model config for a given mode + optional task_type override.

    Routing rules:
    - task_type in {compaction, sub_agent} → always fast
    - otherwise → mode is the primary key
    - session_override: {main: model_name, fast: model_name} from /model command
    - fast_available=False → fall back to main for all fast-model calls
    """
    use_fast = (
        task_type in _FAST_TASK_TYPES
        or _MODE_MODEL.get(mode, "main") == "fast"
    )

    if use_fast and not fast_available:
        use_fast = False  # fallback to main

    if use_fast:
        name = (session_override or {}).get("fast", config.fast)
        base_url = config.fast_url
    else:
        name = (session_override or {}).get("main", config.main)
        base_url = config.main_url

    max_tokens = config.max_tokens.get(mode, config.max_tokens["default"])
    return ModelConfig(name=name, base_url=base_url, max_tokens=max_tokens)

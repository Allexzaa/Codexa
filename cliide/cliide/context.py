"""Token counting, rolling history, auto-compaction, JSONL persistence."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Fallback char-to-token ratio until real tokenizer loads
_CHAR_PER_TOKEN = 3.5

# Compaction summarization prompt
COMPACTION_PROMPT = (
    "Summarize the conversation above. Include: key decisions made, files read or modified "
    "(with paths), code changes applied, errors encountered, and current task state. Be concise."
)


class TokenCounter:
    """
    Counts tokens using the model's own tokenizer.
    Falls back to character estimate while tokenizer loads in background.
    """

    def __init__(self, model_name: str):
        self._tokenizer = None
        self._ready = threading.Event()
        threading.Thread(target=self._load, args=(model_name,), daemon=True).start()

    def _load(self, model_name: str) -> None:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self._tokenizer = tok
            log.debug("Tokenizer loaded for %s", model_name)
        except Exception as e:
            log.warning("Could not load tokenizer for %s: %s — using char estimate", model_name, e)
        finally:
            self._ready.set()

    def count(self, text: str) -> int:
        if self._tokenizer is not None:
            try:
                return len(self._tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass
        return max(1, int(len(text) / _CHAR_PER_TOKEN))

    def count_messages(self, messages: list[dict]) -> int:
        total = 0
        for msg in messages:
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = " ".join(
                    p.get("text", "") for p in content if isinstance(p, dict)
                )
            total += self.count(str(content)) + 4  # OpenAI per-message overhead
        return total


class ContextManager:
    """
    Manages conversation history with token tracking and auto-compaction.
    """

    def __init__(
        self,
        token_counter: TokenCounter,
        context_window: int,
        compaction_keep_turns: int,
        compaction_threshold: float,
        history_path: Path | None = None,
    ):
        self._counter = token_counter
        self._context_window = context_window
        self._keep_turns = compaction_keep_turns
        self._threshold = compaction_threshold
        self._history_path = history_path

        # Ordered list of message dicts
        self._messages: list[dict] = []

        # System prompt (first message, replaced on mode switch)
        self._system_prompt: str | None = None
        self._agent_md: str | None = None

        # File token tracking: {abs_path: token_count}
        self._file_manifest: dict[str, int] = {}

        # Paths invalidated by writes
        self._stale_paths: set[str] = set()

    # ── System prompt ──────────────────────────────────────────────────────────

    def set_system_prompt(self, main_prompt: str, mode_header: str = "", agent_md: str = "") -> None:
        """Build and store the full system prompt. Called on init and mode switch."""
        parts = []
        if mode_header:
            parts.append(mode_header)
        parts.append(main_prompt)

        if agent_md:
            # Cap AGENT.md at 2000 tokens
            token_count = self._counter.count(agent_md)
            if token_count > 2000:
                agent_md = agent_md[:int(2000 * _CHAR_PER_TOKEN)]
                agent_md += "\n[AGENT.md truncated — exceeds 2000 token limit]"
            self._agent_md = agent_md
        else:
            self._agent_md = None

        self._system_prompt = "\n\n".join(p for p in parts if p)

    # ── Message management ────────────────────────────────────────────────────

    def build_messages(self) -> list[dict]:
        """Return the full message list to send to the LLM."""
        result: list[dict] = []

        if self._system_prompt:
            result.append({"role": "system", "content": self._system_prompt})

        if self._agent_md:
            result.append({
                "role": "system",
                "content": f"[Project Memory]\n{self._agent_md}",
            })

        result.extend(self._messages)
        return result

    def append(self, message: dict) -> None:
        self._messages.append(message)
        if self._history_path:
            self._persist_message(message)

    def append_user(self, text: str) -> None:
        self.append({"role": "user", "content": text})

    def append_assistant(self, text: str | None, tool_calls: list | None) -> None:
        msg: dict = {"role": "assistant"}
        if text:
            msg["content"] = text
        if tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in tool_calls
            ]
        self.append(msg)

    def append_tool_result(self, tool_call_id: str, content: str) -> None:
        self.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        })

    def reset_for_new_turn(self) -> None:
        """Called at start of each new user message — no history change, just a marker."""
        pass  # state reset (turns, errors) happens in agent.py

    # ── File manifest ─────────────────────────────────────────────────────────

    def track_file(self, abs_path: str, content: str) -> None:
        token_count = self._counter.count(content)
        self._file_manifest[abs_path] = token_count
        self._stale_paths.discard(abs_path)

    def invalidate_file(self, abs_path: str) -> None:
        self._stale_paths.add(abs_path)

    def file_manifest_summary(self) -> str:
        if not self._file_manifest:
            return ""
        parts = []
        for path, tokens in self._file_manifest.items():
            stale = " [stale]" if path in self._stale_paths else ""
            short = Path(path).name
            parts.append(f"{short} ({tokens} tok){stale}")
        return "Files loaded: " + ", ".join(parts)

    # ── Compaction ────────────────────────────────────────────────────────────

    def should_compact(self) -> bool:
        if len(self._messages) <= self._keep_turns * 2:
            return False  # not enough history to compact; mirrors guard in compact()
        total = self._counter.count_messages(self.build_messages())
        return total / self._context_window >= self._threshold

    def usage_ratio(self) -> float:
        total = self._counter.count_messages(self.build_messages())
        return total / self._context_window

    async def compact(self, llm_call_fn) -> None:
        """
        Summarize old turns via the fast model, replace with a single summary message.
        llm_call_fn: async callable(messages) -> str  (non-streaming, returns text)
        """
        if len(self._messages) <= self._keep_turns * 2:
            return  # not enough history to compact

        keep_count = self._keep_turns * 2  # user + assistant pairs
        to_compact = self._messages[:-keep_count]
        to_keep = self._messages[-keep_count:]

        if not to_compact:
            return

        # Build compaction request
        compact_messages = [
            *(
                [{"role": "system", "content": self._system_prompt}]
                if self._system_prompt else []
            ),
            *to_compact,
            {"role": "user", "content": COMPACTION_PROMPT},
        ]

        summary_text = await llm_call_fn(compact_messages)

        summary_msg = {
            "role": "system",
            "content": f"[Summary of earlier conversation]\n{summary_text}",
        }

        self._messages = [summary_msg] + to_keep
        log.debug("Context compacted — kept %d turns, summarized %d messages", self._keep_turns, len(to_compact))

    # ── Persistence ───────────────────────────────────────────────────────────

    def _persist_message(self, message: dict) -> None:
        if not self._history_path:
            return
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(message) + "\n")
        except OSError as e:
            log.warning("Failed to persist message: %s", e)

    def load_history(self) -> None:
        if not self._history_path or not self._history_path.exists():
            return
        try:
            with open(self._history_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self._messages.append(json.loads(line))
            log.debug("Loaded %d messages from history", len(self._messages))
        except (OSError, json.JSONDecodeError) as e:
            log.warning("Failed to load history: %s", e)

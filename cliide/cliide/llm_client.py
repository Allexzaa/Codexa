"""Async streaming LLM client — OpenAI-compat via local vLLM."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import AsyncGenerator

import httpx
from openai import AsyncOpenAI, APIConnectionError, APIStatusError

from .router import ModelConfig

# Fallback XML tool-call parser for Qwen3-Coder.
# The qwen3_coder vLLM parser triggers on the <tool_call> special token.
# When the model generates reasoning text before the tool call, it sometimes
# skips that token and goes straight to <function=...>, causing the entire XML
# to stream as content with finish_reason="stop".
# These regexes extract tool calls from that content as a fallback.
_FUNC_RE = re.compile(r"<function=(\w+)>(.*?)</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=(\w+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def _extract_xml_tool_calls(content: str) -> tuple[str, list[dict] | None]:
    """
    If content contains <function=...> XML tool calls, extract them and return
    (text_before_xml, list_of_raw_tool_call_dicts).
    Returns (content, None) if no XML tool calls found.
    """
    # Find start of tool call block (with or without <tool_call> wrapper)
    split = content.find("<tool_call>")
    if split == -1:
        split = content.find("<function=")
    if split == -1:
        return content, None

    text_before = content[:split].rstrip()
    xml_part = content[split:]

    raw_calls: list[dict] = []
    for i, (func_name, func_body) in enumerate(_FUNC_RE.findall(xml_part)):
        args: dict = {}
        for param_name, param_val in _PARAM_RE.findall(func_body):
            val: object = param_val.strip()
            # Basic type coercion
            if val in ("true", "True"):
                val = True
            elif val in ("false", "False"):
                val = False
            else:
                try:
                    val = int(val)  # type: ignore[assignment]
                except ValueError:
                    pass
            args[param_name] = val
        raw_calls.append({"id": f"xml_fallback_{i}", "name": func_name, "arguments": args})

    return text_before, raw_calls if raw_calls else None

log = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    text: str | None
    tool_calls: list[ToolCall] | None
    finish_reason: str  # "stop" | "tool_calls" | "length" | "content_filter"
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)


class LLMClient:
    """
    Wraps AsyncOpenAI for streaming chat completions.

    Usage:
        async for delta in client.stream(messages, tools, model_config, cancel_token):
            render(delta)
        response = client.last_response  # LLMResponse after stream exhausted
    """

    MAX_RETRIES = 3
    RETRY_DELAYS = [1, 2, 4]
    RETRY_EXCEPTIONS = (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError, APIConnectionError)

    def __init__(self, connect_timeout: int = 8, first_token_timeout: int = 60,
                 stream_timeout: int = 120):
        self._connect_timeout = connect_timeout
        self._first_token_timeout = first_token_timeout
        self._stream_timeout = stream_timeout
        self.last_response: LLMResponse | None = None

    def _client(self, model_config: ModelConfig, api_key: str) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=api_key,
            base_url=model_config.base_url,
            timeout=httpx.Timeout(
                connect=self._connect_timeout,
                read=self._stream_timeout,
                write=10,
                pool=5,
            ),
            max_retries=0,  # we handle retries ourselves
        )

    async def stream(
        self,
        messages: list[dict],
        model_config: ModelConfig,
        api_key: str,
        cancel_token: asyncio.Event,
        tools: list[dict] | None = None,
    ) -> AsyncGenerator[str, None]:
        """
        Async generator yielding text delta strings.
        After the generator is exhausted, self.last_response is populated.
        Handles retries, cancel token, and first-token timeout.
        """
        self.last_response = None

        for attempt in range(self.MAX_RETRIES):
            try:
                async for delta in self._attempt_stream(
                    messages, model_config, api_key, cancel_token, tools
                ):
                    yield delta
                return  # success
            except self.RETRY_EXCEPTIONS as e:
                if attempt == self.MAX_RETRIES - 1:
                    raise _surface_error(e, model_config.base_url)
                await asyncio.sleep(self.RETRY_DELAYS[attempt])
            except APIStatusError as e:
                if e.status_code == 503 and attempt < self.MAX_RETRIES - 1:
                    await asyncio.sleep(self.RETRY_DELAYS[attempt])
                    continue
                raise
            except asyncio.CancelledError:
                return  # clean cancel

    async def _attempt_stream(
        self,
        messages: list[dict],
        model_config: ModelConfig,
        api_key: str,
        cancel_token: asyncio.Event,
        tools: list[dict] | None,
    ) -> AsyncGenerator[str, None]:
        """Single streaming attempt — no retry logic."""
        client = self._client(model_config, api_key)

        kwargs: dict = dict(
            model=model_config.name,
            messages=messages,
            max_tokens=model_config.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        # Partial tool call assembly state
        tool_call_chunks: dict[int, dict] = {}  # index → {id, name, args_str}
        text_parts: list[str] = []
        finish_reason = "stop"
        usage = TokenUsage()
        first_chunk = True
        # Buffer for clean XML suppression: we hold back content until we're sure
        # it doesn't start an XML tool-call block, then flush.
        _stream_buf = ""
        _xml_suppressed = False  # True once XML block detected; stop yielding
        _XML_MARKERS = ("<tool_call>", "<function=")
        _BUF_FLUSH_THRESHOLD = 48  # flush when buffer exceeds this many chars

        async with client:
            stream = await client.chat.completions.create(**kwargs)

            async for chunk in stream:
                if cancel_token.is_set():
                    self.last_response = None
                    return

                # First-token guard: wrap the very first await above with wait_for externally
                # (done at call site via asyncio.wait_for on the generator's __anext__)
                first_chunk = False

                choice = chunk.choices[0] if chunk.choices else None

                if chunk.usage:
                    usage = TokenUsage(
                        prompt_tokens=chunk.usage.prompt_tokens,
                        completion_tokens=chunk.usage.completion_tokens,
                    )

                if choice is None:
                    continue

                if choice.finish_reason:
                    finish_reason = choice.finish_reason

                delta = choice.delta

                # Text delta
                if delta.content:
                    text_parts.append(delta.content)
                    if not _xml_suppressed:
                        _stream_buf += delta.content
                        # Check if buffer contains an XML tool-call marker
                        marker_pos = -1
                        for marker in _XML_MARKERS:
                            pos = _stream_buf.find(marker)
                            if pos != -1:
                                marker_pos = pos if marker_pos == -1 else min(marker_pos, pos)
                        if marker_pos != -1:
                            # Yield content before the XML marker, then suppress
                            if marker_pos > 0:
                                yield _stream_buf[:marker_pos]
                            _stream_buf = ""
                            _xml_suppressed = True
                        elif len(_stream_buf) > _BUF_FLUSH_THRESHOLD:
                            # No XML found yet — flush safe portion (keep last 12 chars as lookahead)
                            safe = len(_stream_buf) - 12
                            yield _stream_buf[:safe]
                            _stream_buf = _stream_buf[safe:]

                # Tool call delta assembly
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        if idx not in tool_call_chunks:
                            tool_call_chunks[idx] = {"id": "", "name": "", "args_str": ""}
                        entry = tool_call_chunks[idx]
                        if tc_delta.id:
                            entry["id"] = tc_delta.id
                        if tc_delta.function:
                            if tc_delta.function.name:
                                entry["name"] = tc_delta.function.name
                            if tc_delta.function.arguments:
                                entry["args_str"] += tc_delta.function.arguments

        # Flush remaining buffer if stream ended without XML
        if _stream_buf and not _xml_suppressed:
            yield _stream_buf

        # Assemble final tool calls
        tool_calls: list[ToolCall] | None = None
        if tool_call_chunks:
            tool_calls = []
            for idx in sorted(tool_call_chunks):
                entry = tool_call_chunks[idx]
                try:
                    arguments = json.loads(entry["args_str"]) if entry["args_str"] else {}
                except json.JSONDecodeError:
                    arguments = {"_raw": entry["args_str"]}
                tool_calls.append(ToolCall(
                    id=entry["id"],
                    name=entry["name"],
                    arguments=arguments,
                ))

        # Fallback: Qwen3-Coder sometimes skips the <tool_call> special token
        # when generating reasoning text before the tool call.  The vLLM parser
        # only triggers on that token, so the XML leaks into content.  Extract it.
        full_text = "".join(text_parts)
        if not tool_calls and "<function=" in full_text:
            clean_text, xml_calls = _extract_xml_tool_calls(full_text)
            if xml_calls:
                tool_calls = [
                    ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"])
                    for c in xml_calls
                ]
                text_parts = [clean_text] if clean_text else []
                finish_reason = "tool_calls"
                log.debug("XML fallback: extracted %d tool call(s) from content", len(tool_calls))

        self.last_response = LLMResponse(
            text="".join(text_parts) or None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            model=model_config.name,
            usage=usage,
        )


async def validate_models(
    main_url: str, main_name: str, fast_url: str, fast_name: str,
    api_key: str, timeout: int = 3
) -> tuple[bool, bool]:
    """
    Check both endpoints at startup. Returns (main_ok, fast_ok).
    Non-blocking — never raises; logs on failure.
    """
    async def check(url: str, name: str) -> bool:
        try:
            client = AsyncOpenAI(
                api_key=api_key,
                base_url=url,
                timeout=httpx.Timeout(connect=timeout, read=timeout, write=5, pool=5),
                max_retries=0,
            )
            async with client:
                models = await client.models.list()
            ids = [m.id for m in models.data]
            if name not in ids:
                log.warning("Model %s not found at %s (available: %s)", name, url, ids)
                return False
            return True
        except Exception as e:
            log.warning("Health check failed for %s: %s", url, e)
            return False

    main_ok, fast_ok = await asyncio.gather(
        check(main_url, main_name),
        check(fast_url, fast_name),
    )
    return main_ok, fast_ok


def _surface_error(exc: Exception, base_url: str) -> ConnectionError:
    return ConnectionError(
        f"Could not reach inference server at {base_url} — "
        f"is the SSH tunnel running? (original: {exc})"
    )

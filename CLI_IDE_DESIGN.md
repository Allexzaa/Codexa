# CLI IDE — Design & Architecture (v3)

> Revised from full component review — sessions 01–04. All 9 components reviewed and applied.
> Updated session 06: model switch to Qwen3-Coder-30B-A3B-Instruct, vLLM NVFP4 flags,
> cache-priming warmup, sort_keys=True, per-item plan approval, vi mode, enhanced /undo UI.
> Previous version: v2. Review tracker: `COMPONENT_REVIEW.md`.

## Core Concept

A terminal-native coding agent that operates like Claude Code: reads/edits files, runs shell
commands, reasons over codebases, and converses interactively — but drives inference through
local models on the DGX Spark via an OpenAI-compatible API endpoint.

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────┐
│                    User Terminal                     │
│         (prompt_toolkit input / rich output)         │
└───────────────────────┬─────────────────────────────┘
                        │ stdin/stdout  [Ctrl+C → cancel token]
┌───────────────────────▼─────────────────────────────┐
│                   CLI Agent Process                  │
│                                                      │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────┐  │
│  │ REPL / TUI  │  │    Planner   │  │ Context    │  │
│  │ input       │  │ agentic loop │  │ Manager    │  │
│  │ rendering   │  │ error guard  │  │ token count│  │
│  │ --print mode│  │ max-turns    │  │ compaction │  │
│  └─────────────┘  └──────┬───────┘  └────────────┘  │
│                          │                           │
│       ┌──────────────────▼──────────────────────┐    │
│       │            Tool Executor                 │    │
│       │                                          │    │
│       │  Tier 1 (auto):                          │    │
│       │    read_file │ glob │ grep │ list_dir    │    │
│       │                                          │    │
│       │  Tier 2 (confirm once per session):      │    │
│       │    write_file │ edit_file                │    │
│       │                                          │    │
│       │  Tier 3 (confirm every time):            │    │
│       │    bash  [working_dir scoped]            │    │
│       │                                          │    │
│       │  Blocked (require --dangerous flag):     │    │
│       │    rm -rf │ curl|bash │ dd │ mkfs        │    │
│       └──────────────────┬──────────────────────┘    │
│                          │                           │
│       ┌──────────────────▼──────────────────────┐    │
│       │   LLM Client (OpenAI-compat API)         │    │
│       │   streaming SSE │ native tool calling    │    │
│       │   cancel token │ timeout │ retry         │    │
│       └──────────────────┬──────────────────────┘    │
└──────────────────────────┼──────────────────────────┘
                           │ HTTP (LAN / SSH tunnel)
┌──────────────────────────▼──────────────────────────┐
│              DGX Spark — Inference Server             │
│    vLLM (preferred) / Ollama / llama.cpp server      │
│    GB10 Grace Blackwell · 128GB unified memory       │
└─────────────────────────────────────────────────────┘
```

---

## Component Breakdown

### 1. REPL / TUI Layer

- **Input**: `prompt_toolkit` — multiline, history, key bindings
  - `Enter` adds a newline; `Meta+Enter` submits the message
  - Bracketed paste mode enabled
  - Input history persisted at `.cliide/history` (per-project); fallback to
    `~/.local/share/cliide/history`
  - Input locked during active streaming — keystrokes buffered, released on completion
    or `Ctrl+C`
  - vi mode: opt-in via `[ui] vi_mode = true` in config.toml; off by default
- **Output**: `rich` — syntax highlighting, diff rendering, streaming token display
  - `rich.Live` capped at `refresh_per_second=20` to prevent flicker at DGX Spark speeds
    (400+ tok/sec possible); text appended directly to stream, `rich` used for
    post-processing only
  - TTY detection via `isatty()`: strip ANSI in non-TTY (pipe, redirect, CI) using
    `rich.Console(force_terminal=False)`
- **Interrupt**: `Ctrl+C` sets a cancel token on the active LLM stream; returns REPL to
  ready state without killing the process
- **Startup sequence**: display `working_dir` + active model names; health-check both
  DGX Spark endpoints (3s timeout, non-blocking on failure — warn, don't exit); fire
  **cache-priming warmup** as a background `asyncio.create_task` — sends static prefix
  (system prompt + tool schemas + AGENT.md) with `max_tokens=1` to pre-populate the
  server KV cache before the first real request; failures suppressed silently
- **Slash commands** (dict-based registry; `/help` auto-generated from it):

  | Command | Description |
  |---|---|
  | `/help` | Show all commands with descriptions |
  | `/clear` | Clear conversation history |
  | `/compact [--keep N]` | Manually trigger context compaction; `--keep N` overrides `compaction_keep_turns` |
  | `/model [status]` | Switch or inspect active models |
  | `/mode [explore\|plan\|review\|edit]` | Switch agent mode; no arg shows current mode + available |
  | `/tools` | List tools registered in the current mode |
  | `/memory` | View/edit `AGENT.md` (project memory) |
  | `/undo` | Restore `.bak` files written in the current session |
  | `/plan [description]` | Explicitly trigger the plan-before-execute gate |
  | `/show-plan` | Display the last approved plan from `.cliide/current_plan.md` |
  | `/root` | Show resolved `working_dir` and how it was detected |
  | `/paste` | Open `$EDITOR` for long-form multi-paragraph input; submit on save+exit |
  | `/retry` | Re-submit last user message |

- **`--print` mode**: reads prompt from stdin or `--prompt`, writes response to stdout,
  exits. Exit codes: `0` = success, `1` = model/connection error, `2` = tool failure.
  ```bash
  echo "explain this function" | cliide --file src/main.py --print
  git diff HEAD | cliide --print "review this diff for bugs"
  cliide --print "what does this repo do?" > summary.md
  ```
- **`--file <path>`**: prepends file as a code block to the prompt; multiple `--file`
  flags supported
- **Status line**: show `[ctx: N%]` (context usage) and `[Turn N/max]` during active loop

---

### 2. Agent Planner (Agentic Loop)

The loop includes explicit error recovery and loop-break guards. Loop state (`turns`,
`consecutive_errors`) resets to 0 at the start of each new user message before the loop begins.

```
DEFAULT max_turns = 20  (mode-scoped — see §7)
max_consecutive_errors = 3
consecutive_errors = 0
turns = 0

loop:
  turns += 1                                         # increment FIRST, before guard check

  if turns > max_turns:
    render_warning("Max turns reached — stopping")
    break

  response = llm_call(history)                       # streaming, cancelable; returns LLMResponse

  if response.finish_reason == "length":
    render_warning("Response truncated — context window may be too small")
    break

  if response.finish_reason == "content_filter":
    render_warning("Response blocked by content filter")
    break

  if response is empty or invalid:
    render_error("Model returned no response")
    break

  if response.tool_calls:
    results = []
    skip_remaining = False
    for call in response.tool_calls:
      if skip_remaining:
        results.append({"tool_call_id": call.id, "content": "skipped due to prior denial"})
        continue
      validate call schema
        → if invalid: results.append(validation error); consecutive_errors++; continue
      check permission tier
        → if denied by user: results.append(denial message); skip_remaining = True; continue
      result = execute(call)  [timeout: tool_timeout_seconds, default 30s]
        → if timeout: results.append({"error": "tool timed out after 30s"}); consecutive_errors++
        → if error: results.append(error message); consecutive_errors++
        → if PlanGateRequired sentinel: surface [y/n/e] gate to REPL; block until resolved
        → if success: results.append(result); consecutive_errors = 0
      if consecutive_errors >= max_consecutive_errors:
        history.append(results so far as tool messages)  # append before break — never orphan tool_calls
        render_error("Too many consecutive tool errors"); break outer loop
    history.append(all results as tool messages)     # ALWAYS before any break
    continue loop

  elif response.text:
    render(response.text)
    consecutive_errors = 0
    break                                            # done, await next user input
```

**Tool result message format** (OpenAI protocol):
```json
{"role": "tool", "tool_call_id": "<id matching original call>", "content": "<result string>"}
```
The `tool_call_id` must match the ID from the assistant's `tool_calls` entry. Every assistant
`tool_calls` message must be followed by a corresponding `tool` result message — partial
batches (e.g. from denial or timeout) are filled with denial/skip messages before any `break`.

**Key properties:**
- Tool batches executed serially in v1
- Partial batch: collected results + denial/skip appended; outer loop continues (model self-corrects)
- Cancel mid-stream before tool call assembly: discard partial tool call; return to ready state
- Progress indicator shown during loop: `[Turn 3/20] ▶ bash: pytest tests/`
- System prompt: first `{"role": "system", ...}` message in history; replaced atomically on mode switch

---

### 3. Context Manager

- **Conversation history**: rolling window with token counting
- **Token counting**: `transformers.AutoTokenizer.from_pretrained(model_name)` loaded in a
  background thread at startup; fall back to character estimate (`len(text) / 3.5`) until
  tokenizer is ready. Never use `tiktoken` for Qwen/DeepSeek/Mistral — produces incorrect counts.
- **Context window source**: query `GET /v1/models` on the vLLM endpoint at startup to read
  `max_model_len`; fall back to `context_window` in `config.toml` if unavailable
- **File context**: tracks files read in the session; cache invalidated on any `write_file` or
  `edit_file` to that path (marked stale, not deleted)
- **Project memory**: `AGENT.md` at project root — injected as
  `{"role": "system", "content": "[Project Memory]\n<contents>"}` immediately after the main
  system prompt; capped at 2000 tokens (truncated with notice if larger); re-injected on each
  call after `/memory` edit
- **Auto-compaction** — triggered at start of a new loop iteration when history exceeds **70%**
  of the context window (never mid-turn to avoid corrupting in-progress tool chains):
  1. Keep last `compaction_keep_turns = 5` complete turn pairs verbatim (configurable)
  2. Call `fast` model with the compaction prompt on the remainder:
     > *"Summarize the conversation above. Include: key decisions made, files read or modified
     > (with paths), code changes applied, errors encountered, and current task state. Be concise."*
  3. Replace compacted slice with a single `{"role": "system", "content": "[Summary: ...]"}` message
  4. Show spinner: `Compacting context…`
- **Large tool result eviction**: tool results over `tool_result_max_keep_tokens = 500` tokens
  (all tool types: file reads, bash, grep) are dropped from history after the turn that used them;
  configurable
- **History persistence**: serialize as JSONL at `.cliide/history.jsonl` (one JSON object per
  line — appendable, human-readable, crash-safe); loaded on startup with `--resume`
- **File manifest**: track `{path: token_count}` for all files read in session; include as a
  compact block in context: `"Files loaded: src/main.py (420 tok), tests/test_auth.py (210 tok)"`
- **Status line**: `[ctx: N%]` shown in REPL prompt so the user sees context pressure building

---

### 4. Tool Executor

#### Permission Tiers

| Tier | Tools | Behavior |
|---|---|---|
| **Auto** | `read_file`, `glob`, `grep`, `list_dir` | Execute silently, show result |
| **Confirm once** | `write_file`, `edit_file` | Ask once per unique absolute path per session; show unified diff before confirming |
| **Confirm always** | `bash` | Show full command, require `y` before each execution |
| **Blocked** | Destructive patterns | Rejected unless `--dangerous` flag set; `--dangerous` downgrades to confirm-always, not auto-execute |

`confirm-once` session memory: in-memory `set` of confirmed absolute paths; confirmation is per
unique absolute path (`src/main.py` confirmed ≠ `src/utils.py` confirmed).

Destructive pattern blocklist (applied to `bash` commands before execution):
- `rm -rf` / `rm -r /`
- `curl * | bash` / `wget * | sh`
- `chmod 777` / `chown -R`
- `dd if=` / `mkfs` / `fdisk`
- `:(){:|:&};:` (fork bomb)

#### Tool Specifications

| Tool | Description | Safety Notes |
|---|---|---|
| `read_file` | Read file with line numbers; optional `start_line` / `end_line` params | Size limit: 1MB default. Binary detection: scan first 1KB for null bytes. UTF-8 with `errors='replace'`. |
| `write_file` | Full file overwrite with unified diff preview | Atomic: write `.tmp` to same directory as target, then `os.rename()`. Auto-backup to `.cliide/backups/<relative-path>.<ISO-timestamp>.bak`. |
| `edit_file` | Surgical string replace; `replace_all=true` param for multi-match | Same atomic + backup as `write_file`. Multi-match without `replace_all` → error with count. |
| `bash` | Shell command; `cwd` set to `working_dir` | `cwd` is convenience scoping only — not a security boundary. Output: first 5KB + last 5KB with `--- output truncated ---` separator. Non-zero exit returned as error. |
| `glob` | File pattern matching; results capped at 500 paths with notice | Rooted at `working_dir`. |
| `grep` | Regex search; optional `context_lines` param (0–5, equiv. to `grep -C N`) | Rooted at `working_dir`. Result count capped at 200 lines. |
| `web_fetch` | HTTP GET + HTML→markdown conversion | Available in `explore` and `default` modes only. No auth headers. Timeout: 15s. |
| `list_dir` | Directory listing with metadata | Rooted at `working_dir`. |
| `request_plan` | Signal multi-file intent; triggers plan-before-execute gate | See §8. Registered in all modes. |

#### Tool Schema Placement

Tool schemas are passed exclusively via the `tools` API field. They are **not** duplicated in
the system prompt. The model cannot call a tool that is not in its current mode registry.

#### Audit Log

All tool calls + results appended to `.cliide/tool_log.jsonl` (one JSON object per line).
Enables post-session review and supports future `/undo` and forensics.

---

### 5. LLM Client

**All models are local. No request, prompt, file content, or response ever leaves your
infrastructure. The OpenAI-compatible protocol is a transport standard only.**

- **Protocol**: OpenAI Chat Completions API (`POST /v1/chat/completions`) — served locally
  by vLLM on the DGX Spark
- **HTTP client**: `openai` Python SDK (`AsyncOpenAI`); handles SSE, streaming, session
  management. `api_key` passed explicitly in constructor — no `OPENAI_API_KEY` env var reliance.
- **Return type**: `LLMResponse` dataclass:
  ```python
  @dataclass
  class LLMResponse:
      text: str | None
      tool_calls: list[ToolCall] | None
      finish_reason: str          # "stop" | "tool_calls" | "length" | "content_filter"
      usage: TokenUsage           # prompt_tokens, completion_tokens
  ```
- **Streaming interface**: `llm_call` is an async generator that yields text delta strings for
  rendering; tool calls assembled internally from SSE chunks; final `LLMResponse` available
  when stream ends
- **Cancel token**: `asyncio.Event`; set by REPL on `Ctrl+C`; checked per SSE chunk with
  `if cancel_token.is_set(): break`; compatible with `prompt_toolkit`'s asyncio event loop
- **Tool calling**: Native `tools` + `tool_choice` fields only — no XML fallback
- **Timeouts**:
  - Connection timeout: 8 seconds
  - First-token timeout: default 60s; implemented via `asyncio.wait_for` wrapping the first
    chunk await (resets on first data received)
  - Stream read timeout: default 120s (resets per chunk)
- **Retry**: 3 attempts, exponential backoff (1s → 2s → 4s)
  - Retry triggers: `httpx.ConnectError`, `httpx.TimeoutException`,
    `httpx.RemoteProtocolError`, HTTP 503
  - No retry: 400, 422, 404, 401, or any mid-stream failure (partial responses are
    non-deterministic; re-sending generates a different response)
- **`max_tokens`**: passed per-request; mode-scoped defaults (see `[inference.*]` config)
- **Model validation**: on startup, `GET /v1/models` on both endpoints; verify configured
  model IDs appear in response; exit with error if not found
- **Error messages**: `ConnectError` surfaces SSH tunnel hint:
  `"Could not reach DGX Spark at {base_url} — is the SSH tunnel running?"`
- **User-visible status**: spinner with `"Connecting…"` / `"Waiting for first token…"` /
  `"Generating…"` during waits
- **Token usage**: display after each response: `[↑ 1240 | ↓ 342 tokens]`
- **Config**: `~/.config/cliide/config.toml`

```toml
[server]
api_key = "none"                          # local vLLM — any non-empty string

[models]
main = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
main_url = "http://dgx-spark-ip:8000/v1"
fast = "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"
fast_url = "http://dgx-spark-ip:8001/v1"

[inference]
temperature = 0.2
context_window = 262144                   # fallback if vLLM /v1/models unavailable; Qwen3-Coder native 262K

[inference.explore]
max_tokens = 512

[inference.review]
max_tokens = 512

[inference.plan]
max_tokens = 8192

[inference.edit]
max_tokens = 8192

[inference.default]
max_tokens = 8192

[timeouts]
connect = 8
first_token = 60
stream = 120
tool_timeout_seconds = 30

[tools]
max_file_size_mb = 1
max_bash_output_kb = 10                   # first 5KB + last 5KB
max_grep_results = 200
max_glob_results = 500
tool_result_max_keep_tokens = 500
dangerous_mode = false

[context]
compaction_keep_turns = 5
compaction_threshold = 0.70

[ui]
vi_mode = false                           # set true to enable vi keybindings in prompt_toolkit
```

---

### 6. Model Router

The router is a **pure function**: `select_model(mode, task_type, config) → ModelConfig`.
It takes config as a parameter (no module-level singletons); stateless; trivially unit-testable.

```python
@dataclass
class ModelConfig:
    name: str
    base_url: str
    max_tokens: int

TaskType = Literal["codegen", "search", "planning", "review", "qa", "compaction", "sub_agent"]
```

**Routing logic**: `mode` is the primary key. `task_type` is an override for two special
cases only — `compaction` and `sub_agent` always use `fast` regardless of active mode:

| Mode | `task_type` override | Model used |
|---|---|---|
| `default` | — | `main` |
| `explore` | — | `fast` |
| `plan` | — | `main` |
| `review` | — | `fast` |
| `edit` | — | `main` |
| any | `compaction` | `fast` |
| any | `sub_agent` | `fast` |

**Fallback**: if `fast` endpoint fails health check at startup, log warning and fall back to
`main` for all `fast` calls; no silent failure mid-session.

**Runtime override**: `/model` writes an in-session override dict `{main: ..., fast: ...}`;
router checks in-session override first, then `config.toml`; override not persisted to disk.

**`/model status`**: show active model names, both URLs, and startup health check results.

---

### 7. Agent Modes

Mode switches are applied at the **start of the next user turn** — never mid-turn or mid-loop.
A `/mode` command issued during active streaming is queued and applied when the current turn
completes. Mode always resets to `default` on startup (never persisted across sessions).

**`on_mode_change` sequence** (all five steps, in order):
1. Update tool registry
2. Update model routing
3. Update system prompt header
4. Update `max_turns`
5. Redraw REPL prompt (color + mode name)

No-op if already in the requested mode; print: `Already in <mode> mode`.

**System prompt header per mode** (one line, injected before main system prompt):

| Mode | Header |
|---|---|
| `explore` | `"Read-only analysis mode."` |
| `plan` | `"Produce a numbered implementation plan only. Do not execute."` |
| `review` | `"Code review mode. Identify issues only."` |
| `edit` | `"File editing mode. Apply changes precisely."` |
| `default` | (none) |

**Mode table:**

| Mode | Command | Tools Available | Model | `max_turns` | Prompt color |
|---|---|---|---|---|---|
| **Default** | (none) | All tiers | `main` | 20 | terminal default |
| **Explore** | `/mode explore` | `read_file`, `glob`, `grep`, `list_dir`, `web_fetch` | `fast` | 5 | cyan |
| **Plan** | `/mode plan` | `read_file`, `glob`, `grep`, `list_dir` | `main` | 10 | yellow |
| **Review** | `/mode review` | `read_file`, `glob`, `grep`, `list_dir` | `fast` | 5 | blue |
| **Edit** | `/mode edit` | All tools | `main` | 20 | green |

`default` = conversational with all tools; `edit` = signals explicit write intent +
auto-triggers plan-before-execute gate for >2 files.

In `explore` and `review` modes, write tools are **architecturally absent** from the tool
registry — not gated behind a permission prompt. The model cannot call a tool that does not
exist in its registry.

**`/mode` (no arg)**: print current mode + available modes:
`Current: explore | Available: default, explore, plan, review, edit`

**Mode switch confirmation line**: on `/mode X`, print one-line summary:
e.g. `[explore] Read-only tools. Fast model. Max 5 turns.`

**Phase 3 — Custom agents**: run as temporary mode overrides; `on_mode_change` called with
agent config (from `.cliide/agents/*.toml`); tool registry and system prompt replaced by
agent's TOML definition; mode reverts to previous on completion.

---

### 8. Plan-Before-Execute

A mandatory review gate before any multi-file write operation. Separates reasoning from
execution and makes the agent's intent explicit before it acts.

#### Trigger Mechanism

The agent signals multi-file intent by calling the `request_plan` tool (registered in all
modes). The system prompt instructs the model to call it before editing more than 2 files:

```json
{
  "tool": "request_plan",
  "args": {
    "changes": [
      {"file": "src/auth.py", "description": "Add OAuth2 callback handler"},
      {"file": "tests/test_auth.py", "description": "Add tests for OAuth2 flow"},
      {"file": "docs/auth.md", "description": "Update authentication docs"}
    ],
    "rationale": "Three files require synchronized changes to implement the feature safely"
  }
}
```

The tool executor returns a `PlanGateRequired(plan_data)` sentinel instead of a string result.
The agentic loop catches this sentinel, surfaces the gate to the REPL, and **blocks** until the
user responds. No `edit_file` or `write_file` calls are executed before the gate resolves.

**">2 files" threshold**: count unique absolute paths in `request_plan.changes` that are
targeted by `write_file` or `edit_file`; reads and `bash` commands are excluded.

**Nested gate prevention**: `request_plan` in `plan` mode is a no-op, returning
`{"status": "already in plan mode"}`. Gate only fires from `default` and `edit` modes.

**Manual trigger**: `/plan [description]` — submits the current task to the agent in plan
mode explicitly, bypassing the 2-file threshold.

#### Gate Flow

```
1. Agent (default/edit mode) calls request_plan(changes, rationale)
2. Tool executor returns PlanGateRequired sentinel
3. Agentic loop pauses; REPL displays plan as numbered table:

   Plan — 3 files to modify:
   ┌───┬──────────────────────┬──────────────────────────────────────────┐
   │ # │ File                 │ Change                                   │
   ├───┼──────────────────────┼──────────────────────────────────────────┤
   │ 1 │ src/auth.py          │ Add OAuth2 callback handler              │
   │ 2 │ tests/test_auth.py   │ Add tests for OAuth2 flow                │
   │ 3 │ docs/auth.md         │ Update authentication docs               │
   └───┴──────────────────────┴──────────────────────────────────────────┘
   Rationale: Three files require synchronized changes...

   [y] execute   [n] cancel   [e] edit plan   [p] per-item

4. [y] approve  → restore pre_plan_mode; switch to edit mode; append approved plan to
                  history as system note; agentic loop continues execution
5. [n] cancel   → delete .cliide/current_plan.md; restore pre_plan_mode; REPL ready
6. [e] edit     → write plan to temp file; open $EDITOR; read back on save+exit;
                  re-present gate with updated plan (max 5 edit cycles; 6th forces [y/n])
7. [p] per-item → prompt [y/n/q] for each file individually; approved subset proceeds;
                  [q] during iteration cancels remaining items; empty approval = cancel all
```

#### State Management

- **Pre-gate mode**: stored as `pre_plan_mode` at gate entry; restored after execution completes
- **Plan persistence**: written to `.cliide/current_plan.md` on gate entry; overwritten each
  gate; deleted on cancel; retained on approval for reference during execution
- **Planning turn budget**: plan mode `max_turns=10` applies during the planning phase; if
  exhausted without calling `request_plan`, gate fires with empty plan + warning:
  `"Agent did not produce a plan within 10 turns — review before proceeding"`
- **`/show-plan`**: displays `.cliide/current_plan.md` from the last approved plan

---

### 9. Project Root (`working_dir`)

Every file and shell operation is anchored to a project root.

#### Detection

On startup, `working_dir` is determined in this order:

1. **`--dir <path>`**: explicit; must exist and be a directory — exit with error if not
2. **Walk upward from `cwd`**, stopping at filesystem root (`/`) or `$HOME` without a match:
   - `.cliide/` directory (highest priority — tool's own anchor, VCS-independent)
   - `.git` (directory **or** file — file form indicates a git worktree; both valid)
   - `.hg`
   - `pyproject.toml`
   - `package.json`
3. **Fallback**: `cwd` (log: `"No project marker found — using cwd as project root"`)

`working_dir` is **fixed at startup** — no mid-session change in v1. Restart with `--dir`
to change it.

#### Path Validation

All file tool paths (`read_file`, `write_file`, `edit_file`, `glob`, `grep`, `list_dir`) are
validated before execution:

1. Resolve to absolute path: `Path(supplied_path).resolve()`
2. Resolve `working_dir` itself: `Path(working_dir).resolve()` (stored at startup — handles
   symlinked `working_dir`)
3. Check containment: `resolved_path.is_relative_to(resolved_working_dir)` (Python 3.9+)
4. If not contained: reject with error showing both paths:
   `"Path /etc/passwd is outside project root ~/Dev/myproject — use --dangerous to allow access outside the project root"`

This covers `../` traversal **and** absolute paths (e.g. `/etc/passwd`) — both are rejected.
`bash` is **not** path-validated — it is controlled by the destructive blocklist and
permission system only (`cwd=working_dir` is convenience scoping, not a security boundary).

#### REPL Prompt Display

- Substitute `$HOME` prefix with `~`
- Truncate to last 2 path components if full path > 40 chars: `~/…/my/project`
- Format: `cliide [~/Dev/myproject] [explore] >`

#### `/root` Command

Print resolved `working_dir` and detection method:
`"Project root: ~/Dev/myproject (detected via .git)"`

---

## DGX Spark Setup

### Hardware Specs

| Component | Spec |
|---|---|
| Chip | NVIDIA GB10 Grace Blackwell Superchip |
| Memory | 128GB LPDDR5x unified (CPU + GPU shared) |
| Memory bandwidth | 273 GB/s |
| Compute | ~1 petaFLOP FP4 / 1000 AI TOPS |
| Storage | 4TB NVMe SSD |

The unified memory architecture means the full 128GB pool is available for model weights + KV
cache — no discrete VRAM limit. This is a significant advantage for large models.

### Inference Server Options

| Server | Best For | Notes |
|---|---|---|
| **vLLM** | Production, multi-user, best throughput | Recommended — native OpenAI-compat + tool calling |
| **Ollama** | Quick start, local dev | Good for testing; tool calling support varies by model |
| **llama.cpp server** | Quantized models, low-overhead | Use for INT4/INT8 if vLLM is not available |

### Recommended Models for Coding

| Model | Size | Quantization | vLLM Tool Parser | DGX Spark Status |
|---|---|---|---|---|
| **`Qwen3-Coder-30B-A3B-Instruct`** ✓ | 30B MoE (~3B active) | **NVFP4 recommended** | `qwen3` | **Primary — ~67 tok/s NVFP4; 30–35 tok/s BF16** |
| `DeepSeek-Coder-V2-Lite-Instruct` | 16B | Optional | `--trust-remote-code` | Excellent, full BF16 OK (fast model) |
| `Qwen2.5-Coder-32B-Instruct` | 32B dense | INT4 or INT8 required | `hermes` | 7 tok/s BF16 — avoid dense BF16 |
| `Mistral-Small-24B-Instruct-2501` | 24B | Optional | `mistral` | Excellent, full BF16 OK |

**KV cache memory note**: For a coding agent sending large file contents, KV cache adds
significant overhead on top of model weights:
- 2K token context → ~10% additional memory
- 8K token context → ~40% additional memory

For `Qwen2.5-Coder-32B` at BF16 (~77GB weights), an 8K context adds ~30GB → exceeds 128GB.
**Use INT4 quantization (~18GB weights) which leaves ~110GB for KV cache and system overhead.**

> **Known constraint**: Both models share unified memory on DGX Spark. Heavy `main` model use
> increases KV cache pressure and can degrade `fast` model response times. If throughput issues
> arise, run `fast` with lower `--max-model-len` to reduce its KV cache footprint.

### vLLM Launch Commands

Both models run locally on the DGX Spark. Simplest setup: two vLLM processes, `main` on
port 8000 and `fast` on port 8001. Use `scripts/launch-vllm.sh` for the recommended
configuration — it sets all required flags automatically.

**Critical flags for Blackwell (SM12.1 / DGX Spark):**
- `VLLM_FLASHINFER_MOE_BACKEND=latency` — **REQUIRED**; the `throughput` backend has SM12.1
  kernel bugs that corrupt MoE outputs silently
- `--gpu-memory-utilization 0.80` — 0.90 causes OOM after 170K+ token sessions
- `--enable-prefix-caching` — 60–82% cache hit rate on coding workloads; major TTFT reduction
- `--quantization nvfp4` — +58% throughput over BF16 on Blackwell; use Marlin backend

```bash
# Recommended: use the launch script
./scripts/launch-vllm.sh

# Manual — Qwen3-Coder-30B-A3B-Instruct (primary, NVFP4)
VLLM_FLASHINFER_MOE_BACKEND=latency \
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --port 8000 \
  --quantization nvfp4 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.80 \
  --max-num-batched-tokens 32768 \
  --trust-remote-code

# DeepSeek-Coder-V2-Lite — fast model, full precision OK
vllm serve deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct \
  --port 8001 \
  --gpu-memory-utilization 0.80 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code

# Qwen2.5-Coder-32B — legacy, INT4 required (dense; 7 tok/s BF16 unacceptable)
vllm serve Qwen/Qwen2.5-Coder-32B-Instruct \
  --port 8000 \
  --quantization int4 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

**Prompt structure for APC (prefix caching) hash stability** — must never be reordered:
1. Static system prompt
2. Static tool definitions (passed via `tools` API field — never duplicated in messages)
3. AGENT.md contents (injected as second system message)
4. Conversation history (append-only)
5. New user message (always at tail — never cached)

Always serialize tool results with `json.dumps(result, sort_keys=True)` to keep key ordering
deterministic, which prevents APC block hash mismatches from equivalent but differently-ordered
JSON objects.

---

## Implementation Plan

### Language Choice

**Python** — fastest to build, rich ecosystem (`openai`, `rich`, `prompt_toolkit`,
`transformers` for tokenizer). Correct choice for v1.

### Phase 1 — Minimal Viable Agent

1. `config.py` — load `~/.config/cliide/config.toml`; detect project `working_dir` with
   priority-ordered marker detection; resolve and store canonical `working_dir`
2. `llm_client.py` — async streaming `AsyncOpenAI` client; `LLMResponse` dataclass;
   cancel token; first-token timeout; retry with backoff; model validation at startup
3. `router.py` — `select_model(mode, task_type, config) → ModelConfig`; pure function;
   `ModelConfig` dataclass; in-session override dict
4. `tools.py` — `read_file` (line range, size + binary guard), `write_file` (atomic + backup),
   `edit_file` (atomic + backup + multi-match guard), `bash` (scoped `cwd`, truncation),
   `glob` (500 cap), `grep` (context lines), `list_dir`, `web_fetch`, `request_plan`
5. `permissions.py` — three-tier permission system; `confirm-once` in-memory path set;
   destructive pattern blocklist; `--dangerous` flag handling; unified diff preview
6. `agent.py` — agentic loop with turn counter, error recovery, `finish_reason` handling,
   state reset per user turn, tool result format, plan gate sentinel handling,
   cancel token support
7. `context.py` — background tokenizer load; char estimate fallback; rolling history;
   70% compaction trigger; `fast` model summarization; JSONL persistence; file manifest
8. `modes.py` — mode definitions with tool registries, model routing, system prompt headers,
   `max_turns`, prompt colors; `on_mode_change` sequence
9. `repl.py` — `prompt_toolkit` REPL; `Meta+Enter` submit; input locking; bracketed paste;
   streaming render (20fps cap); TTY detection; `--print` mode; startup sequence;
   slash command registry; status line (`[ctx: N%]`, `[Turn N/max]`)
10. `render.py` — `rich` syntax highlighting; unified diff; spinner; plan gate table display;
    status messages; token usage line

### Phase 2 — Agent Workflow & Polish

- `/undo` ✓ — numbered list of 10 recent backups with timestamps; pick by number or Enter
- `/compact` ✓ — manual context compaction with optional `--keep N`
- `/memory` ✓ — view/edit `AGENT.md`; hot-reloads into next call
- `/model` ✓ — runtime model switch + `/model status`
- `--resume` ✓ — reload `.cliide/history.jsonl` from previous session
- vi mode ✓ — `[ui] vi_mode = true` in config.toml
- Per-item plan approval ✓ — `[p]` option in plan gate; `y/n/q` per file
- Cache-priming warmup ✓ — background task at startup pre-populates server KV cache
- `/opusplan` — plan mode → auto-switch to edit on approval (Phase 2 remainder)
- Multi-file context awareness

### Phase 3 — Advanced Agent Capabilities

- `/task "<prompt>"` — spawn isolated sub-agent (`fast` model + read-only tools);
  result injected back as a summary block
- `.cliide/agents/*.toml` — custom agent registry (Security Reviewer, Tech Lead, etc.);
  each defines `model`, `system_prompt`, `tools`; runs as temporary mode override
- `/review <agent-name>` — invoke a custom review agent on current context
- `/worktree` — create an isolated git worktree before a risky refactor
- Background parallel tasks — independent agents concurrently with streaming results
- MCP server support — adopt existing tool ecosystem
- Embeddings-based codebase indexing — local via `sentence-transformers`, stored in SQLite
- LSP integration — diagnostics from language server as tool results
- `git_status`, `git_diff`, `git_commit` tools

---

## Key Design Decisions

**Native tool calling only**: All recommended models support native function calling via
their vLLM tool parsers. XML fallback dropped — too brittle for production use.

**`request_plan` as plan gate trigger**: The model explicitly signals multi-file intent via
a tool call before any writes occur. No heuristics, no post-hoc detection. Plan data is
structured in the tool args, shows up in the audit log, and prevents partial-edit inconsistency.

**Streaming with cancel token**: `asyncio.Event` threaded through the LLM client, checked on
every SSE chunk. `Ctrl+C` sets it; stream aborts cleanly; REPL returns to ready state.

**Atomic writes**: All `write_file` / `edit_file` write `.tmp` to the same directory as the
target (prevents `EXDEV` across filesystems), then `os.rename()` (atomic on POSIX). Original
backed up to `.cliide/backups/<path>.<timestamp>.bak`.

**Token counting**: `transformers.AutoTokenizer` loaded in a background thread; char estimate
used until ready. Never use `tiktoken` for Qwen/DeepSeek/Mistral — produces wrong counts.

**Path validation via `Path.is_relative_to()`**: Resolves symlinks on both sides before
comparison. Covers `../` traversal and absolute paths equally. Applied to file tools only;
`bash` is controlled by blocklist + permissions.

**Compaction at 70%**: A single turn at DGX Spark speeds can consume 3–5K tokens. Compact
at 70% (not 80%) to guarantee headroom for at least one more full turn.

**Mode-scoped `max_turns`**: explore=5, plan=10, review=5, edit=20, default=20. Matched to
the expected reasoning depth of each mode — explore tasks should resolve in a few steps;
edit tasks may need deep multi-step execution.

**Router as pure function**: `select_model(mode, task_type, config) → ModelConfig`. Stateless,
no side effects, trivially unit-testable without mocking file I/O.

**Network**: DGX Spark and dev machine on the same LAN or connected via SSH tunnel. Set
`base_url` in `config.toml`. The `api_key` field is required by the OpenAI SDK but vLLM
accepts any non-empty string.

---

## File Structure

```
cliide/
├── cliide/
│   ├── __init__.py
│   ├── config.py          # toml loader; working_dir detection + validation
│   ├── llm_client.py      # AsyncOpenAI streaming client; LLMResponse; cancel; retry
│   ├── router.py          # select_model(mode, task_type, config) → ModelConfig
│   ├── tools.py           # tool implementations + request_plan
│   ├── permissions.py     # three-tier permission system; blocklist; diff preview
│   ├── modes.py           # mode definitions: tool registry + model + max_turns per mode
│   ├── agent.py           # agentic loop; error recovery; plan gate; cancel token
│   ├── context.py         # token counting; history; auto-compaction; file manifest
│   ├── repl.py            # prompt_toolkit REPL; --print mode; slash command registry
│   └── render.py          # rich rendering; diff; spinner; plan table; status
├── pyproject.toml
└── README.md

# Per-project runtime directory (auto-created):
.cliide/
├── history.jsonl          # conversation history (JSONL, --resume)
├── current_plan.md        # last plan-gate plan
├── tool_log.jsonl         # tool call audit log
├── history                # readline/prompt_toolkit input history
└── backups/               # <relative-path>.<ISO-timestamp>.bak files
    └── src/
        └── main.py.2026-02-26T14:32:00.bak

# Phase 3 additions:
.cliide/agents/
├── security-reviewer.toml
├── code-reviewer.toml
└── tech-lead.toml
```

---

## What Makes This Different From Cursor/VS Code + Ollama

- **Pure CLI** — works over SSH, in containers, on headless servers
- **Composable** — pipe-friendly (`git diff | cliide --print "review for bugs"`)
- **Your inference** — zero data leaves your network, full model control
- **Hackable** — you own every layer: loop, tools, prompts, models
- **Production-ready loop** — error recovery, permission tiers, atomic writes, cancel support,
  plan gate, path validation, context compaction

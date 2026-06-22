<div align="center">
  <img src="assets/icon.jpeg" alt="Codexa Logo" width="300" />
  <br/>
  <img src="assets/title.svg" alt="Codexa" width="480" />
  <br/>
  <p><strong>A terminal-native coding agent powered by local models — built for speed, privacy, and full control.</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-8B5CF6?style=flat-square&logo=python&logoColor=white" />
    <img src="https://img.shields.io/badge/vLLM-Inference-06B6D4?style=flat-square" />
    <img src="https://img.shields.io/badge/Qwen3--Coder-30B-A855F7?style=flat-square" />
    <img src="https://img.shields.io/badge/DGX%20Spark-SM12.1a-1D4ED8?style=flat-square&logo=nvidia&logoColor=white" />
    <img src="https://img.shields.io/badge/license-MIT-22C55E?style=flat-square" />
  </p>
</div>

---

Codexa is a **Claude Code-style agentic coding assistant that runs entirely on your local hardware**. It combines a polished terminal UI with a streaming LLM agent, three-tier permission controls, and an intelligent plan-before-execute gate — all without sending a single token to an external API.

---

## Features

| | |
|---|---|
| **Local inference** | Runs on vLLM via OpenAI-compatible API — no cloud, no data leakage |
| **Agentic tool loop** | 9 built-in tools: read, write, edit, grep, glob, bash, diff, plan, undo |
| **Agent modes** | `explore` `plan` `review` `edit` — scoped tool registries per mode |
| **Plan gate** | Auto-triggers a structured plan table for tasks touching >2 files |
| **Three-tier permissions** | `auto` / `confirm-once` / `confirm-always` / `blocked` |
| **Rich terminal UI** | `❯` prompt, collapsed diffs with `[v]` expand, tool progress indicators |
| **Context management** | Rolling history, 70% compaction threshold, JSONL persistence |
| **XML fallback parser** | Handles model-side tool-call token elision gracefully |
| **Session history** | `.cliide/history.jsonl` + `.cliide/tool_log.jsonl` audit trail |

---

## Architecture

```
cliide/
├── agent.py        — Agentic loop: turns, finish_reason, plan gate, cancel token
├── config.py       — TOML config loader, working_dir detection, path display
├── context.py      — Token counter (bg thread), rolling history, 70% compaction
├── llm_client.py   — AsyncOpenAI streaming, LLMResponse, retry, XML fallback
├── modes.py        — Mode configs: tool lists, max_turns, colors
├── permissions.py  — 3-tier permission system, confirm-once path set, blocklist
├── render.py       — Rich: diffs, plan table, spinner, progress, startup banner
├── repl.py         — prompt_toolkit REPL, /commands, --print mode, startup
├── router.py       — Model selector: ModelConfig(name, base_url, max_tokens)
└── tools.py        — 9 tools + request_plan + PlanGateRequired; OpenAI schemas
```

**Model routing:**

| Role | Model | Backend | Speed |
|---|---|---|---|
| Main | `Qwen3-Coder-30B-A3B-Instruct` | NVFP4 + MARLIN | ~48 tok/s |
| Fast | `DeepSeek-Coder-V2-Lite-Instruct` | BF16 | — |

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/Allexzaa/Codexa.git
cd Codexa

python -m venv ~/.venvs/cliide
source ~/.venvs/cliide/bin/activate
pip install -e cliide/
```

### 2. Configure

Create `~/.config/cliide/config.toml`:

```toml
[model]
main   = "Qwen3-Coder-30B-A3B-Instruct"
fast   = "DeepSeek-Coder-V2-Lite-Instruct"
base_url = "http://localhost:8000/v1"
api_key  = "local"

[agent]
max_turns = 20
```

### 3. Start the inference server (DGX Spark / vLLM)

```bash
bash CLAUDE-MEMORY/scripts/launch-vllm.sh > /tmp/vllm.log 2>&1 &
# Wait ~2-3 minutes, then verify:
curl -s http://localhost:8000/v1/models | python3 -m json.tool
```

### 4. Run Codexa

> Codexa is an interactive REPL — run it in your own terminal (not from within an agent session).

```bash
cliide --dir /path/to/your/project
```

---

## Agent Modes

Switch modes with `/mode <name>`:

| Mode | Command | Purpose | Tools |
|---|---|---|---|
| Default | — | Full access | All tools |
| Explore | `/mode explore` | Read-only codebase navigation | read, grep, glob |
| Plan | `/mode plan` | Read + plan, no writes | read, grep, glob, plan |
| Review | `/mode review` | Code review (read-only) | read, grep, glob |
| Edit | `/mode edit` | Full edit access | All tools |

---

## Slash Commands

| Command | Description |
|---|---|
| `/mode <name>` | Switch agent mode |
| `/plan` | Manually trigger plan-before-execute |
| `/permissions` | View and save permission settings |
| `/undo` | Undo last file change (restores from backup) |
| `/help` | Show all commands |
| `Ctrl+P` | Command palette |
| `Ctrl+C` | Cancel current agent operation |

---

## Permission System

Every tool call is classified into one of three tiers:

| Tier | Behavior | Examples |
|---|---|---|
| `auto` | Executes without prompting | `read_file`, `grep`, `glob` |
| `confirm-once` | Ask once per path, remember for session | `write_file`, `edit_file` |
| `confirm-always` | Always ask, every invocation | `bash` |
| `blocked` | Never allowed | Configured per-project |

At any confirmation prompt:

```
[y] Yes   [a] Always   [n] No   [d] Never
```

---

## Plan Gate

For tasks touching more than 2 files, Codexa automatically pauses and renders a structured plan table before executing:

```
┌─────────────────────────────────────────────┐
│  Plan — 3 files                             │
├──┬─────────────────┬───────────────────────┤
│ 1│ src/auth.py     │ Add JWT validation     │
│ 2│ src/routes.py   │ Protect /admin routes  │
│ 3│ tests/test_auth │ Add auth test suite    │
└──┴─────────────────┴───────────────────────┘
  [a] Approve   [e] Edit   [c] Cancel
```

---

## Project Files

Codexa writes all session state to `.cliide/` in your project directory:

```
.cliide/
├── history.jsonl      — conversation history (JSONL)
├── tool_log.jsonl     — full audit log of every tool call
└── backups/           — timestamped file backups before every edit
```

---

## vLLM Environment (DGX Spark / SM12.1a)

The launch script sets the required environment variables for Blackwell-generation GPUs:

```bash
TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
VLLM_FLASHINFER_MOE_BACKEND=latency
VLLM_NVFP4_GEMM_BACKEND=marlin
VLLM_TEST_FORCE_FP8_MARLIN=1
```

GPU memory utilization is capped at `0.80` to prevent OOM on long sessions. The NVFP4 quantization of Qwen3-Coder-30B achieves ~48 tok/s on SM12.1a hardware — 7× faster than BF16 at full precision.

---

## Requirements

- Python 3.10+
- vLLM serving an OpenAI-compatible endpoint
- DGX Spark or any NVIDIA GPU with 24 GB+ VRAM (for NVFP4 models)

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
  <sub>Built with <a href="https://github.com/vllm-project/vllm">vLLM</a> · <a href="https://github.com/Textualize/rich">Rich</a> · <a href="https://github.com/prompt-toolkit/python-prompt-toolkit">prompt_toolkit</a></sub>
</div>

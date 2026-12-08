# llmdiff

Zero-dependency Python CLI to compare LLM outputs side-by-side across models, prompts, or saved files.

```text
$ llmdiff run --prompt "Explain Raft consensus in 3 bullet points" --a gpt-4o-mini --b grok-3-mini
llmdiff  gpt-4o-mini  vs  grok-3-mini
Summary: 68.4% similar | lines 3 -> 3 (0) | words 41 -> 38 (-3) | +0 -0 ~2
  A [gpt-4o-mini]: ttft 240ms, total 690ms, tokens 74 (19 in / 55 out), cost $0.000036
  B [grok-3-mini]: ttft 310ms, total 820ms, tokens 71 (19 in / 52 out), cost $0.000032
-----------------------------------------------+-----------------------------------------------
gpt-4o-mini                                    | grok-3-mini
-----------------------------------------------+-----------------------------------------------
   1 - Leader Election: Nodes elect one leader |    1 - Leader Election: Nodes elect one leader
     per term using randomized timeouts.       |      per term using randomized timeouts.
   2 - Log Replication: The leader appends     ~    2 - Log Replication: The leader broadcasts
     commands and replicates them to followers ~      log entries and commits once a majority
     before committing.                        ~      acknowledges.
   3 - Safety: Only nodes with up-to-date logs ~    3 - Safety: Election restrictions guarantee
     can win an election.                      ~      every committed entry survives failover.
-----------------------------------------------+-----------------------------------------------
```

## Features

- **Zero dependencies** — pure Python 3.10+ standard library (`urllib.request`, `difflib`, `concurrent.futures`, `json`).
- **Any OpenAI-compatible endpoint** — OpenAI, xAI (`grok-*`), Ollama (`ollama/<model>`), OpenRouter, vLLM, or any custom `--base-url`.
- **Concurrent execution & live telemetry** — calls both endpoints in parallel, streaming SSE to measure TTFT, total latency, token usage, and estimated USD cost.
- **Offline file comparison** — diff two saved text or JSON outputs (`llmdiff compare a.txt b.txt`) with automatic JSON key-sorting and pretty-printing.
- **Multiple export formats** — terminal side-by-side, unified diff, GitHub-flavored Markdown (`--report`), self-contained dark-mode HTML (`--html`), and structured JSON (`--json`).

## Install

```bash
pip install git+https://github.com/rfc1180/llmdiff.git
```

Or run directly from a clone:

```bash
PYTHONPATH=src python3 -m llmdiff --help
```

## Quick Start

### Compare two models live

```bash
export OPENAI_API_KEY="sk-..."
export XAI_API_KEY="xai-..."

llmdiff run \
  --prompt "Explain Raft consensus" \
  --a gpt-4o-mini \
  --b grok-3-mini \
  --temperature 0 \
  --report diff.md \
  --html report.html
```

### Compare two prompts on the same model

```bash
llmdiff run \
  --a gpt-4o-mini \
  --prompt-a "Summarize this incident in 3 bullets." \
  --prompt-b "Summarize this incident in 3 bullets with root cause first."
```

### Compare local Ollama or custom OpenAI-compatible servers

```bash
llmdiff run \
  --prompt "Write a SQL query to find duplicate emails" \
  --a ollama/llama3.2 \
  --b ollama/qwen2.5-coder
```

### Compare two saved output files offline

```bash
llmdiff compare baseline.txt candidate.txt
llmdiff compare a.json b.json --format unified --fail-on-diff
```

## CLI Reference

### `llmdiff run`

| Flag | Description |
| --- | --- |
| `--prompt TEXT` | Shared user prompt (`-` reads from stdin) |
| `--prompt-file PATH` | Read shared prompt from a file |
| `--prompt-a`, `--prompt-b` | Per-side prompt overrides (for prompt A/B testing) |
| `--a MODEL` | Model name for side A (required) |
| `--b MODEL` | Model name for side B (defaults to `--a` if prompts/systems/URLs differ) |
| `--base-url`, `--base-url-a`, `--base-url-b` | OpenAI-compatible base URLs |
| `--api-key-a`, `--api-key-b` | Per-side API keys (defaults to `OPENAI_API_KEY`, `XAI_API_KEY`, `OPENROUTER_API_KEY`) |
| `--system`, `--system-a`, `--system-b` | System prompt(s) |
| `--temperature FLOAT` | Sampling temperature (default: `0.0`) |
| `--max-tokens INT` | Maximum completion tokens |
| `--timeout FLOAT` | HTTP timeout in seconds (default: `60`) |
| `--no-stream` | Disable SSE streaming |
| `--format side\|unified\|markdown\|html\|json` | Stdout format (default: `side`) |
| `--json` | Shorthand for `--format json` |
| `--report PATH` | Write a Markdown report file |
| `--html PATH` | Write a self-contained dark-mode HTML report file |
| `--width INT` | Override terminal width in `side` mode |
| `--no-color` | Disable ANSI colors (also respects `NO_COLOR`) |
| `--raw` | Disable automatic JSON pretty-printing before diffing |
| `--fail-on-diff` | Exit with code `1` if outputs differ |

### `llmdiff compare <file_a> <file_b>`

Supports `--label-a`, `--label-b`, `--format`, `--json`, `--report`, `--html`, `--width`, `--no-color`, `--raw`, and `--fail-on-diff`.

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success (or outputs are identical when `--fail-on-diff` is set) |
| `1` | Outputs differ (only when `--fail-on-diff` is passed) |
| `2` | Usage error, invalid flags, or missing input file |
| `3` | API, HTTP, or network error during `llmdiff run` |

## License

MIT

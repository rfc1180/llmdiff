"""Terminal (side-by-side & unified), Markdown, HTML, and JSON renderers."""

from __future__ import annotations

import html
import json
import os
import shutil
import sys
import textwrap
from typing import Any, Dict, List, Optional, Tuple

from .client import CompletionResult
from .diffing import DiffRow, DiffSummary
from .pricing import format_cost

# ANSI color codes
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_CYAN = "\033[36m"


def should_use_color(*, no_color: bool = False, stream: Any = None) -> bool:
    """Return True if ANSI colors should be emitted."""
    if no_color or os.environ.get("NO_COLOR") is not None:
        return False
    target = stream if stream is not None else sys.stdout
    return bool(hasattr(target, "isatty") and target.isatty())


def _style(text: str, code: str, *, color: bool) -> str:
    if not color or not code:
        return text
    return f"{code}{text}{_RESET}"


def _fmt_ms(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    return f"{ms:.0f}ms"


def _fmt_delta(a: int, b: int) -> str:
    diff = b - a
    sign = "+" if diff > 0 else ""
    return f"{a} -> {b} ({sign}{diff})"


def _fmt_tokens(res: CompletionResult) -> str:
    if res.total_tokens is None and res.prompt_tokens is None and res.completion_tokens is None:
        return "n/a"
    p = res.prompt_tokens if res.prompt_tokens is not None else "?"
    c = res.completion_tokens if res.completion_tokens is not None else "?"
    t = res.total_tokens if res.total_tokens is not None else "?"
    return f"{t} ({p} in / {c} out)"


def _wrap_cell(text: str, width: int) -> List[str]:
    if width <= 1:
        return [text[:1]]
    if not text:
        return [""]
    wrapped = textwrap.wrap(
        text,
        width=width,
        replace_whitespace=False,
        drop_whitespace=False,
        break_long_words=True,
        break_on_hyphens=False,
    )
    return wrapped or [""]


def _render_header_lines(
    diff: DiffSummary,
    result_a: Optional[CompletionResult],
    result_b: Optional[CompletionResult],
    *,
    color: bool,
) -> List[str]:
    lines: List[str] = []
    title = f"llmdiff  {diff.label_a}  vs  {diff.label_b}"
    lines.append(_style(title, _BOLD + _CYAN, color=color))

    sim_pct = f"{diff.similarity * 100:.1f}%"
    status = "IDENTICAL" if diff.identical else f"{sim_pct} similar"
    stats = (
        f"Summary: {status} | "
        f"lines {_fmt_delta(diff.lines_a, diff.lines_b)} | "
        f"words {_fmt_delta(diff.words_a, diff.words_b)} | "
        f"+{diff.added_lines} -{diff.removed_lines} ~{diff.changed_lines}"
    )
    if diff.json_normalized:
        stats += " | JSON normalized"
    lines.append(_style(stats, _DIM, color=color))

    if result_a is not None and result_b is not None:
        a_line = (
            f"  A [{result_a.label}]: "
            f"ttft {_fmt_ms(result_a.ttft_ms)}, total {_fmt_ms(result_a.latency_ms)}, "
            f"tokens {_fmt_tokens(result_a)}, cost {format_cost(result_a.cost_usd)}"
        )
        b_line = (
            f"  B [{result_b.label}]: "
            f"ttft {_fmt_ms(result_b.ttft_ms)}, total {_fmt_ms(result_b.latency_ms)}, "
            f"tokens {_fmt_tokens(result_b)}, cost {format_cost(result_b.cost_usd)}"
        )
        lines.append(_style(a_line, _DIM, color=color))
        lines.append(_style(b_line, _DIM, color=color))

    return lines


def render_side_by_side(
    diff: DiffSummary,
    result_a: Optional[CompletionResult] = None,
    result_b: Optional[CompletionResult] = None,
    *,
    width: Optional[int] = None,
    color: bool = False,
) -> str:
    """Render a side-by-side terminal comparison table."""
    total_width = width or shutil.get_terminal_size((120, 40)).columns
    total_width = max(total_width, 60)

    # Layout: "NNNN <left> | NNNN <right>"
    num_w = 4
    sep = " | "
    col_w = max(20, (total_width - len(sep) - (num_w + 1) * 2) // 2)
    half_w = num_w + 1 + col_w

    out = _render_header_lines(diff, result_a, result_b, color=color)
    rule = "-" * half_w + "-+-" + "-" * half_w
    out.append(_style(rule, _DIM, color=color))

    hdr_left = f"{diff.label_a[:half_w]:<{half_w}}"
    hdr_right = f"{diff.label_b[:half_w]:<{half_w}}"
    out.append(_style(hdr_left, _BOLD, color=color) + sep + _style(hdr_right, _BOLD, color=color))
    out.append(_style(rule, _DIM, color=color))

    marker_map = {"equal": " ", "replace": "~", "delete": "-", "insert": "+"}

    for row in diff.rows:
        left_chunks = _wrap_cell(row.left_text, col_w)
        right_chunks = _wrap_cell(row.right_text, col_w)
        height = max(len(left_chunks), len(right_chunks))
        marker = marker_map.get(row.tag, " ")

        for idx in range(height):
            l_no = f"{row.left_no:>{num_w}}" if (idx == 0 and row.left_no is not None) else " " * num_w
            r_no = f"{row.right_no:>{num_w}}" if (idx == 0 and row.right_no is not None) else " " * num_w
            l_txt = left_chunks[idx] if idx < len(left_chunks) else ""
            r_txt = right_chunks[idx] if idx < len(right_chunks) else ""

            left_cell = f"{l_no} {l_txt:<{col_w}}"
            right_cell = f"{r_no} {r_txt:<{col_w}}"

            if row.tag == "delete":
                left_cell = _style(left_cell, _RED, color=color)
                mid = _style(f" {marker} ", _RED, color=color)
            elif row.tag == "insert":
                right_cell = _style(right_cell, _GREEN, color=color)
                mid = _style(f" {marker} ", _GREEN, color=color)
            elif row.tag == "replace":
                left_cell = _style(left_cell, _YELLOW, color=color)
                right_cell = _style(right_cell, _YELLOW, color=color)
                mid = _style(f" {marker} ", _YELLOW, color=color)
            else:
                mid = _style(sep, _DIM, color=color)

            out.append(f"{left_cell}{mid}{right_cell}")

    out.append(_style(rule, _DIM, color=color))
    return "\n".join(out) + "\n"


def render_unified(
    diff: DiffSummary,
    result_a: Optional[CompletionResult] = None,
    result_b: Optional[CompletionResult] = None,
    *,
    color: bool = False,
) -> str:
    """Render a unified diff with summary header."""
    out = _render_header_lines(diff, result_a, result_b, color=color)
    out.append("")
    if diff.identical:
        out.append(_style("Outputs are identical.", _GREEN, color=color))
        return "\n".join(out) + "\n"

    for line in diff.unified_lines:
        if line.startswith("+++") or line.startswith("---"):
            out.append(_style(line, _BOLD, color=color))
        elif line.startswith("@@"):
            out.append(_style(line, _CYAN, color=color))
        elif line.startswith("+"):
            out.append(_style(line, _GREEN, color=color))
        elif line.startswith("-"):
            out.append(_style(line, _RED, color=color))
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def render_markdown(
    diff: DiffSummary,
    result_a: Optional[CompletionResult] = None,
    result_b: Optional[CompletionResult] = None,
    *,
    prompt_a: Optional[str] = None,
    prompt_b: Optional[str] = None,
) -> str:
    """Render a GitHub-flavored Markdown comparison report."""
    lines: List[str] = [
        f"# llmdiff: `{diff.label_a}` vs `{diff.label_b}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Similarity | {diff.similarity * 100:.1f}% ({'identical' if diff.identical else 'different'}) |",
        f"| Lines | {_fmt_delta(diff.lines_a, diff.lines_b)} (+{diff.added_lines} / -{diff.removed_lines} / ~{diff.changed_lines}) |",
        f"| Words | {_fmt_delta(diff.words_a, diff.words_b)} |",
        f"| Characters | {_fmt_delta(diff.chars_a, diff.chars_b)} |",
    ]

    if result_a is not None and result_b is not None:
        lines.extend(
            [
                "",
                "## Run Metrics",
                "",
                f"| Metric | `{result_a.label}` | `{result_b.label}` |",
                "| --- | --- | --- |",
                f"| Model | `{result_a.resolved_model}` | `{result_b.resolved_model}` |",
                f"| TTFT | {_fmt_ms(result_a.ttft_ms)} | {_fmt_ms(result_b.ttft_ms)} |",
                f"| Total latency | {_fmt_ms(result_a.latency_ms)} | {_fmt_ms(result_b.latency_ms)} |",
                f"| Tokens | {_fmt_tokens(result_a)} | {_fmt_tokens(result_b)} |",
                f"| Est. cost | {format_cost(result_a.cost_usd)} | {format_cost(result_b.cost_usd)} |",
            ]
        )

    if prompt_a is not None:
        lines.extend(["", "## Prompt", ""])
        if prompt_b is not None and prompt_b != prompt_a:
            lines.extend(
                [
                    f"**A (`{diff.label_a}`):**",
                    "```text",
                    prompt_a,
                    "```",
                    "",
                    f"**B (`{diff.label_b}`):**",
                    "```text",
                    prompt_b,
                    "```",
                ]
            )
        else:
            lines.extend(["```text", prompt_a, "```"])

    lines.extend(["", "## Unified Diff", ""])
    if diff.identical:
        lines.append("_Outputs are identical._")
    else:
        lines.append("```diff")
        lines.extend(diff.unified_lines)
        lines.append("```")

    lines.extend(
        [
            "",
            f"## Output A: `{diff.label_a}`",
            "",
            "```text",
            diff.text_a,
            "```",
            "",
            f"## Output B: `{diff.label_b}`",
            "",
            "```text",
            diff.text_b,
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def render_html(
    diff: DiffSummary,
    result_a: Optional[CompletionResult] = None,
    result_b: Optional[CompletionResult] = None,
    *,
    prompt_a: Optional[str] = None,
    prompt_b: Optional[str] = None,
) -> str:
    """Render a self-contained dark-mode HTML comparison page."""
    esc = html.escape

    def _row_html(row: DiffRow) -> str:
        l_no = str(row.left_no) if row.left_no is not None else ""
        r_no = str(row.right_no) if row.right_no is not None else ""
        cls = f"row-{row.tag}"
        return (
            f'<tr class="{cls}">'
            f'<td class="ln">{l_no}</td>'
            f'<td class="code left"><pre>{esc(row.left_text)}</pre></td>'
            f'<td class="ln">{r_no}</td>'
            f'<td class="code right"><pre>{esc(row.right_text)}</pre></td>'
            f"</tr>"
        )

    rows_html = "\n".join(_row_html(r) for r in diff.rows)

    metrics_cards = ""
    if result_a is not None and result_b is not None:
        metrics_cards = f"""
        <div class="cards">
          <div class="card">
            <div class="card-title">A &middot; {esc(result_a.label)}</div>
            <div class="card-grid">
              <span>TTFT</span><strong>{esc(_fmt_ms(result_a.ttft_ms))}</strong>
              <span>Total</span><strong>{esc(_fmt_ms(result_a.latency_ms))}</strong>
              <span>Tokens</span><strong>{esc(_fmt_tokens(result_a))}</strong>
              <span>Est. Cost</span><strong>{esc(format_cost(result_a.cost_usd))}</strong>
            </div>
          </div>
          <div class="card">
            <div class="card-title">B &middot; {esc(result_b.label)}</div>
            <div class="card-grid">
              <span>TTFT</span><strong>{esc(_fmt_ms(result_b.ttft_ms))}</strong>
              <span>Total</span><strong>{esc(_fmt_ms(result_b.latency_ms))}</strong>
              <span>Tokens</span><strong>{esc(_fmt_tokens(result_b))}</strong>
              <span>Est. Cost</span><strong>{esc(format_cost(result_b.cost_usd))}</strong>
            </div>
          </div>
        </div>
        """

    prompt_section = ""
    if prompt_a is not None:
        if prompt_b is not None and prompt_b != prompt_a:
            prompt_section = (
                '<section class="prompt-box">'
                f"<div><span class=\"badge\">Prompt A</span><pre>{esc(prompt_a)}</pre></div>"
                f"<div><span class=\"badge\">Prompt B</span><pre>{esc(prompt_b)}</pre></div>"
                "</section>"
            )
        else:
            prompt_section = (
                '<section class="prompt-box">'
                f"<div><span class=\"badge\">Prompt</span><pre>{esc(prompt_a)}</pre></div>"
                "</section>"
            )

    sim_pct = f"{diff.similarity * 100:.1f}%"
    status_badge = "IDENTICAL" if diff.identical else f"{sim_pct} similar"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>llmdiff &mdash; {esc(diff.label_a)} vs {esc(diff.label_b)}</title>
<style>
  :root {{
    --bg: #0d1117;
    --panel: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --add-bg: rgba(46, 160, 67, 0.16);
    --del-bg: rgba(248, 81, 73, 0.16);
    --chg-bg: rgba(210, 153, 34, 0.16);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.5;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 16px;
  }}
  h1 {{ margin: 0; font-size: 20px; font-weight: 600; }}
  .stats {{ color: var(--muted); font-size: 13px; }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(88, 166, 255, 0.14);
    color: var(--accent);
    font-size: 12px;
    font-weight: 600;
  }}
  .cards {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }}
  .card, .prompt-box {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 16px;
  }}
  .prompt-box {{
    margin-bottom: 16px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px;
  }}
  .prompt-box pre {{
    margin: 8px 0 0;
    white-space: pre-wrap;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
    color: var(--text);
  }}
  .card-title {{ font-weight: 600; margin-bottom: 8px; color: var(--accent); font-size: 14px; }}
  .card-grid {{
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 4px 16px;
    font-size: 13px;
  }}
  .card-grid span {{ color: var(--muted); }}
  .diff-wrap {{
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--panel);
  }}
  table {{ width: 100%; border-collapse: collapse; table-layout: fixed; }}
  thead th {{
    text-align: left;
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    font-size: 13px;
    color: var(--muted);
    background: #12171e;
  }}
  td {{ vertical-align: top; border-bottom: 1px solid rgba(48, 54, 61, 0.45); }}
  td.ln {{
    width: 46px;
    padding: 3px 8px;
    text-align: right;
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
    user-select: none;
  }}
  td.code {{ width: calc(50% - 46px); padding: 3px 10px; }}
  td.code.left {{ border-right: 1px solid var(--border); }}
  td.code pre {{
    margin: 0;
    white-space: pre-wrap;
    word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
  }}
  tr.row-delete td.left {{ background: var(--del-bg); }}
  tr.row-insert td.right {{ background: var(--add-bg); }}
  tr.row-replace td.left, tr.row-replace td.right {{ background: var(--chg-bg); }}
</style>
</head>
<body>
  <header>
    <h1>llmdiff &middot; {esc(diff.label_a)} vs {esc(diff.label_b)}</h1>
    <div class="stats">
      <span class="badge">{esc(status_badge)}</span>
      &nbsp; lines {esc(_fmt_delta(diff.lines_a, diff.lines_b))}
      &middot; words {esc(_fmt_delta(diff.words_a, diff.words_b))}
      &middot; +{diff.added_lines} / -{diff.removed_lines} / ~{diff.changed_lines}
    </div>
  </header>
  {metrics_cards}
  {prompt_section}
  <div class="diff-wrap">
    <table>
      <thead>
        <tr>
          <th class="ln">#</th>
          <th>{esc(diff.label_a)}</th>
          <th class="ln">#</th>
          <th>{esc(diff.label_b)}</th>
        </tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
  </div>
</body>
</html>
"""


def build_json_payload(
    diff: DiffSummary,
    result_a: Optional[CompletionResult] = None,
    result_b: Optional[CompletionResult] = None,
) -> Dict[str, Any]:
    """Build a JSON-serializable report dictionary."""
    payload: Dict[str, Any] = {
        "label_a": diff.label_a,
        "label_b": diff.label_b,
        "identical": diff.identical,
        "similarity": diff.similarity,
        "json_normalized": diff.json_normalized,
        "stats": {
            "lines_a": diff.lines_a,
            "lines_b": diff.lines_b,
            "words_a": diff.words_a,
            "words_b": diff.words_b,
            "chars_a": diff.chars_a,
            "chars_b": diff.chars_b,
            "added_lines": diff.added_lines,
            "removed_lines": diff.removed_lines,
            "changed_lines": diff.changed_lines,
        },
        "unified_diff": list(diff.unified_lines),
        "output_a": diff.text_a,
        "output_b": diff.text_b,
    }
    if result_a is not None and result_b is not None:
        payload["runs"] = {
            "a": _result_to_dict(result_a),
            "b": _result_to_dict(result_b),
        }
    return payload


def _result_to_dict(res: CompletionResult) -> Dict[str, Any]:
    return {
        "label": res.label,
        "model": res.model,
        "resolved_model": res.resolved_model,
        "base_url": res.base_url,
        "ttft_ms": res.ttft_ms,
        "latency_ms": res.latency_ms,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "total_tokens": res.total_tokens,
        "cost_usd": res.cost_usd,
        "finish_reason": res.finish_reason,
        "streamed": res.streamed,
    }


def render_json(
    diff: DiffSummary,
    result_a: Optional[CompletionResult] = None,
    result_b: Optional[CompletionResult] = None,
) -> str:
    """Serialize comparison result as formatted JSON."""
    return json.dumps(build_json_payload(diff, result_a, result_b), indent=2, ensure_ascii=False) + "\n"

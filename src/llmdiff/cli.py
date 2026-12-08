"""Command-line interface for llmdiff."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from . import __version__
from .client import CompletionResult, EndpointConfig, LLMRequestError, run_pair
from .diffing import DiffSummary, compute_diff, load_text_file
from .render import (
    render_html,
    render_json,
    render_markdown,
    render_side_by_side,
    render_unified,
    should_use_color,
)

EXIT_OK = 0
EXIT_DIFF = 1
EXIT_USAGE = 2
EXIT_API_ERROR = 3


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llmdiff",
        description="Compare LLM outputs side-by-side across models, prompts, or saved files.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"llmdiff {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- `llmdiff run` ---
    run_p = subparsers.add_parser(
        "run",
        help="Query two OpenAI-compatible endpoints concurrently and diff their outputs.",
    )
    run_p.add_argument("--prompt", help="Prompt text (use '-' to read from stdin).")
    run_p.add_argument("--prompt-file", help="Path to a file containing the prompt.")
    run_p.add_argument("--prompt-a", help="Override prompt for side A (for prompt A/B testing).")
    run_p.add_argument("--prompt-b", help="Override prompt for side B (for prompt A/B testing).")
    run_p.add_argument("--a", required=True, help="Model name for side A (e.g. gpt-4o-mini).")
    run_p.add_argument(
        "--b",
        help="Model name for side B (defaults to --a when comparing prompt/system variants).",
    )
    run_p.add_argument("--base-url", help="Shared OpenAI-compatible base URL for both sides.")
    run_p.add_argument("--base-url-a", help="OpenAI-compatible base URL for side A.")
    run_p.add_argument("--base-url-b", help="OpenAI-compatible base URL for side B.")
    run_p.add_argument("--api-key-a", help="API key for side A (defaults to env vars).")
    run_p.add_argument("--api-key-b", help="API key for side B (defaults to env vars).")
    run_p.add_argument("--label-a", help="Custom display label for side A.")
    run_p.add_argument("--label-b", help="Custom display label for side B.")
    run_p.add_argument("--system", help="Shared system prompt for both sides.")
    run_p.add_argument("--system-a", help="Override system prompt for side A.")
    run_p.add_argument("--system-b", help="Override system prompt for side B.")
    run_p.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0).",
    )
    run_p.add_argument("--max-tokens", type=int, help="Maximum completion tokens.")
    run_p.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP request timeout in seconds (default: 60).",
    )
    run_p.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable SSE streaming (disables granular TTFT measurement).",
    )
    _add_output_flags(run_p)

    # --- `llmdiff compare` ---
    cmp_p = subparsers.add_parser(
        "compare",
        help="Compare two saved text or JSON output files offline.",
    )
    cmp_p.add_argument("file_a", help="Path to output file A.")
    cmp_p.add_argument("file_b", help="Path to output file B.")
    cmp_p.add_argument("--label-a", help="Custom display label for file A.")
    cmp_p.add_argument("--label-b", help="Custom display label for file B.")
    _add_output_flags(cmp_p)

    return parser


def _add_output_flags(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--format",
        choices=("side", "unified", "markdown", "html", "json"),
        default="side",
        help="Stdout output format (default: side).",
    )
    subparser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Shorthand for --format json.",
    )
    subparser.add_argument("--report", help="Write a Markdown comparison report to this file.")
    subparser.add_argument("--html", help="Write a self-contained dark-mode HTML report to this file.")
    subparser.add_argument("--width", type=int, help="Terminal width override for side-by-side mode.")
    subparser.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")
    subparser.add_argument(
        "--raw",
        action="store_true",
        help="Disable automatic JSON pretty-printing/key-sorting before diffing.",
    )
    subparser.add_argument(
        "--fail-on-diff",
        action="store_true",
        help="Exit with code 1 if outputs differ (useful in CI).",
    )


def _resolve_prompts(args: argparse.Namespace) -> tuple[str, str]:
    base_prompt: Optional[str] = None
    if args.prompt is not None:
        if args.prompt == "-":
            base_prompt = sys.stdin.read()
        else:
            base_prompt = args.prompt
    elif args.prompt_file is not None:
        base_prompt = load_text_file(args.prompt_file)

    prompt_a = args.prompt_a if args.prompt_a is not None else base_prompt
    prompt_b = args.prompt_b if args.prompt_b is not None else base_prompt

    if prompt_a is None or prompt_b is None:
        raise ValueError("Provide --prompt (or --prompt-file), or both --prompt-a and --prompt-b.")
    return prompt_a, prompt_b


def _emit_outputs(
    args: argparse.Namespace,
    diff: DiffSummary,
    result_a: Optional[CompletionResult] = None,
    result_b: Optional[CompletionResult] = None,
    *,
    prompt_a: Optional[str] = None,
    prompt_b: Optional[str] = None,
) -> int:
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            render_markdown(diff, result_a, result_b, prompt_a=prompt_a, prompt_b=prompt_b),
            encoding="utf-8",
        )

    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(
            render_html(diff, result_a, result_b, prompt_a=prompt_a, prompt_b=prompt_b),
            encoding="utf-8",
        )

    fmt = "json" if args.as_json else args.format
    use_color = should_use_color(no_color=args.no_color)

    if fmt == "json":
        sys.stdout.write(render_json(diff, result_a, result_b))
    elif fmt == "unified":
        sys.stdout.write(render_unified(diff, result_a, result_b, color=use_color))
    elif fmt == "markdown":
        sys.stdout.write(render_markdown(diff, result_a, result_b, prompt_a=prompt_a, prompt_b=prompt_b))
    elif fmt == "html":
        sys.stdout.write(render_html(diff, result_a, result_b, prompt_a=prompt_a, prompt_b=prompt_b))
    else:
        sys.stdout.write(
            render_side_by_side(diff, result_a, result_b, width=args.width, color=use_color)
        )

    if args.fail_on_diff and not diff.identical:
        return EXIT_DIFF
    return EXIT_OK


def _handle_run(args: argparse.Namespace) -> int:
    try:
        prompt_a, prompt_b = _resolve_prompts(args)
    except (ValueError, OSError) as exc:
        print(f"llmdiff: {exc}", file=sys.stderr)
        return EXIT_USAGE

    system_a = args.system_a if args.system_a is not None else args.system
    system_b = args.system_b if args.system_b is not None else args.system
    base_url_a = args.base_url_a or args.base_url
    base_url_b = args.base_url_b or args.base_url

    model_a = args.a
    model_b = args.b
    if not model_b:
        if prompt_a != prompt_b or system_a != system_b or base_url_a != base_url_b:
            model_b = model_a
        else:
            print(
                "llmdiff: --b is required unless comparing different prompts, systems, or base URLs.",
                file=sys.stderr,
            )
            return EXIT_USAGE

    label_a = args.label_a or (f"{model_a} (A)" if model_a == model_b else model_a)
    label_b = args.label_b or (f"{model_b} (B)" if model_a == model_b else model_b)

    config_a = EndpointConfig(
        label=label_a,
        model=model_a,
        prompt=prompt_a,
        system=system_a,
        base_url=base_url_a,
        api_key=args.api_key_a,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        stream=not args.no_stream,
    )
    config_b = EndpointConfig(
        label=label_b,
        model=model_b,
        prompt=prompt_b,
        system=system_b,
        base_url=base_url_b,
        api_key=args.api_key_b,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        stream=not args.no_stream,
    )

    try:
        result_a, result_b = run_pair(config_a, config_b)
    except LLMRequestError as exc:
        print(f"llmdiff: {exc}", file=sys.stderr)
        return EXIT_API_ERROR

    diff = compute_diff(
        result_a.text,
        result_b.text,
        label_a=label_a,
        label_b=label_b,
        raw=args.raw,
    )
    return _emit_outputs(
        args,
        diff,
        result_a,
        result_b,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
    )


def _handle_compare(args: argparse.Namespace) -> int:
    path_a = Path(args.file_a)
    path_b = Path(args.file_b)
    for p in (path_a, path_b):
        if not p.is_file():
            print(f"llmdiff: file not found: {p}", file=sys.stderr)
            return EXIT_USAGE

    try:
        text_a = load_text_file(path_a)
        text_b = load_text_file(path_b)
    except OSError as exc:
        print(f"llmdiff: {exc}", file=sys.stderr)
        return EXIT_USAGE

    label_a = args.label_a or path_a.name
    label_b = args.label_b or path_b.name
    diff = compute_diff(text_a, text_b, label_a=label_a, label_b=label_b, raw=args.raw)
    return _emit_outputs(args, diff)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point returning an integer exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else EXIT_USAGE

    if args.command == "run":
        return _handle_run(args)
    if args.command == "compare":
        return _handle_compare(args)
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())

"""End-to-end CLI tests for `llmdiff run` and `llmdiff compare`."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from llmdiff.cli import EXIT_API_ERROR, EXIT_DIFF, EXIT_OK, EXIT_USAGE, main
from tests.mock_server import MockOpenAIServer


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestCompareCLI(unittest.TestCase):
    def test_compare_formats_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file_a = root / "a.txt"
            file_b = root / "b.txt"
            md_out = root / "out" / "diff.md"
            html_out = root / "out" / "report.html"

            file_a.write_text("Leader handles writes.\nFollowers replicate logs.\n", encoding="utf-8")
            file_b.write_text("Leader handles writes.\nFollowers verify and replicate logs.\n", encoding="utf-8")

            # Side-by-side + report + html
            code, stdout, stderr = _run_cli(
                [
                    "compare",
                    str(file_a),
                    str(file_b),
                    "--format",
                    "side",
                    "--width",
                    "100",
                    "--no-color",
                    "--report",
                    str(md_out),
                    "--html",
                    str(html_out),
                ]
            )
            self.assertEqual(code, EXIT_OK, stderr)
            self.assertIn("a.txt", stdout)
            self.assertIn("b.txt", stdout)
            self.assertTrue(md_out.is_file())
            self.assertTrue(html_out.is_file())
            self.assertIn("## Unified Diff", md_out.read_text(encoding="utf-8"))
            self.assertIn("<!DOCTYPE html>", html_out.read_text(encoding="utf-8"))

            # Unified format
            code, stdout, _ = _run_cli(["compare", str(file_a), str(file_b), "--format", "unified"])
            self.assertEqual(code, EXIT_OK)
            self.assertIn("--- a.txt", stdout)

            # JSON format + --fail-on-diff
            code, stdout, _ = _run_cli(["compare", str(file_a), str(file_b), "--json", "--fail-on-diff"])
            self.assertEqual(code, EXIT_DIFF)
            payload = json.loads(stdout)
            self.assertFalse(payload["identical"])
            self.assertEqual(payload["stats"]["lines_a"], 2)

    def test_compare_missing_file_returns_usage_error(self) -> None:
        code, _, stderr = _run_cli(["compare", "nonexistent_a.txt", "nonexistent_b.txt"])
        self.assertEqual(code, EXIT_USAGE)
        self.assertIn("file not found", stderr)


class TestRunCLI(unittest.TestCase):
    def test_run_concurrent_json_and_reports(self) -> None:
        responses = {
            "gpt-4o-mini": {
                "content": "1. Leader Election\n2. Log Replication\n3. Safety",
                "prompt_tokens": 25,
                "completion_tokens": 18,
            },
            "grok-3-mini": {
                "content": "1. Leader Election\n2. Log Replication\n3. Cluster Safety",
                "prompt_tokens": 25,
                "completion_tokens": 20,
            },
        }
        with MockOpenAIServer(responses) as srv, tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "run.md"
            html_path = Path(tmp) / "run.html"
            code, stdout, stderr = _run_cli(
                [
                    "run",
                    "--prompt",
                    "Explain Raft consensus",
                    "--a",
                    "gpt-4o-mini",
                    "--b",
                    "grok-3-mini",
                    "--base-url-a",
                    srv.base_url,
                    "--base-url-b",
                    srv.base_url,
                    "--temperature",
                    "0",
                    "--report",
                    str(md_path),
                    "--html",
                    str(html_path),
                    "--json",
                ]
            )
            self.assertEqual(code, EXIT_OK, stderr)
            data = json.loads(stdout)
            self.assertFalse(data["identical"])
            self.assertEqual(data["runs"]["a"]["model"], "gpt-4o-mini")
            self.assertEqual(data["runs"]["b"]["model"], "grok-3-mini")
            self.assertEqual(data["runs"]["a"]["total_tokens"], 43)
            self.assertEqual(data["runs"]["b"]["total_tokens"], 45)
            self.assertIsNotNone(data["runs"]["a"]["cost_usd"])
            self.assertTrue(md_path.is_file())
            self.assertTrue(html_path.is_file())
            self.assertIn("## Run Metrics", md_path.read_text(encoding="utf-8"))

    def test_run_prompt_ab_same_model(self) -> None:
        responses = {
            "gpt-4o-mini": {
                "content": "Same output",
                "prompt_tokens": 10,
                "completion_tokens": 5,
            }
        }
        with MockOpenAIServer(responses) as srv:
            code, stdout, stderr = _run_cli(
                [
                    "run",
                    "--a",
                    "gpt-4o-mini",
                    "--prompt-a",
                    "Prompt v1",
                    "--prompt-b",
                    "Prompt v2",
                    "--base-url",
                    srv.base_url,
                    "--fail-on-diff",
                ]
            )
            self.assertEqual(code, EXIT_OK, stderr)
            self.assertIn("IDENTICAL", stdout)

    def test_run_api_error_exit_code(self) -> None:
        responses = {
            "gpt-4o-mini": {"content": "ok"},
            "grok-3-mini": {"status": 500, "error": "Upstream failure"},
        }
        with MockOpenAIServer(responses) as srv:
            code, _, stderr = _run_cli(
                [
                    "run",
                    "--prompt",
                    "Hello",
                    "--a",
                    "gpt-4o-mini",
                    "--b",
                    "grok-3-mini",
                    "--base-url",
                    srv.base_url,
                ]
            )
            self.assertEqual(code, EXIT_API_ERROR)
            self.assertIn("Upstream failure", stderr)

    def test_run_missing_prompt_exit_code(self) -> None:
        code, _, stderr = _run_cli(["run", "--a", "gpt-4o-mini", "--b", "grok-3-mini"])
        self.assertEqual(code, EXIT_USAGE)
        self.assertIn("--prompt", stderr)


if __name__ == "__main__":
    unittest.main()

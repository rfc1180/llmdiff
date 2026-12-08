"""Tests for diff computation, JSON normalization, and renderers."""

from __future__ import annotations

import json
import unittest

from llmdiff.diffing import compute_diff
from llmdiff.render import render_html, render_json, render_markdown, render_side_by_side, render_unified


class TestDiffing(unittest.TestCase):
    def test_identical_texts(self) -> None:
        diff = compute_diff("alpha\nbeta", "alpha\nbeta", label_a="a.txt", label_b="b.txt")
        self.assertTrue(diff.identical)
        self.assertEqual(diff.similarity, 1.0)
        self.assertEqual(diff.added_lines, 0)
        self.assertEqual(diff.removed_lines, 0)
        self.assertEqual(diff.changed_lines, 0)
        self.assertEqual(diff.unified_lines, ())

    def test_added_removed_and_changed_lines(self) -> None:
        text_a = "line 1\nline 2 old\nline 3\nremoved line"
        text_b = "line 1\nline 2 new\nline 3\nadded one\nadded two"
        diff = compute_diff(text_a, text_b, label_a="A", label_b="B")
        self.assertFalse(diff.identical)
        self.assertGreater(diff.similarity, 0.4)
        self.assertLess(diff.similarity, 1.0)
        self.assertEqual(diff.lines_a, 4)
        self.assertEqual(diff.lines_b, 5)
        self.assertGreaterEqual(diff.changed_lines, 1)
        self.assertGreaterEqual(diff.added_lines, 1)
        self.assertTrue(any(line.startswith("@@") for line in diff.unified_lines))

    def test_json_normalization_and_raw_mode(self) -> None:
        a = '{"b": 2, "a": 1}'
        b = '{"a": 1, "b": 2}'
        diff_norm = compute_diff(a, b)
        self.assertTrue(diff_norm.json_normalized)
        self.assertTrue(diff_norm.identical)

        diff_raw = compute_diff(a, b, raw=True)
        self.assertFalse(diff_raw.json_normalized)
        self.assertFalse(diff_raw.identical)

    def test_renderers_produce_expected_output(self) -> None:
        diff = compute_diff("hello <world>\nline two", "hello world\nline three", label_a="m1", label_b="m2")

        side = render_side_by_side(diff, width=90, color=False)
        self.assertIn("llmdiff  m1  vs  m2", side)
        self.assertIn("line two", side)
        self.assertIn("line three", side)

        uni = render_unified(diff, color=False)
        self.assertIn("--- m1", uni)
        self.assertIn("+++ m2", uni)

        md = render_markdown(diff, prompt_a="Say hello")
        self.assertIn("# llmdiff: `m1` vs `m2`", md)
        self.assertIn("```diff", md)
        self.assertIn("Say hello", md)

        doc = render_html(diff, prompt_a="Say hello")
        self.assertIn("<!DOCTYPE html>", doc)
        self.assertIn("hello &lt;world&gt;", doc)
        self.assertIn("--bg: #0d1117;", doc)

        parsed = json.loads(render_json(diff))
        self.assertEqual(parsed["label_a"], "m1")
        self.assertFalse(parsed["identical"])
        self.assertEqual(parsed["stats"]["lines_a"], 2)


if __name__ == "__main__":
    unittest.main()

"""Diff computation, text statistics, and JSON normalization."""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class DiffRow:
    """A single aligned row for side-by-side comparison."""

    tag: str  # "equal", "replace", "delete", "insert"
    left_no: Optional[int]
    left_text: str
    right_no: Optional[int]
    right_text: str


@dataclass(frozen=True)
class DiffSummary:
    """Computed diff statistics and aligned representations."""

    label_a: str
    label_b: str
    text_a: str
    text_b: str
    identical: bool
    similarity: float
    lines_a: int
    lines_b: int
    words_a: int
    words_b: int
    chars_a: int
    chars_b: int
    added_lines: int
    removed_lines: int
    changed_lines: int
    rows: Tuple[DiffRow, ...]
    unified_lines: Tuple[str, ...]
    json_normalized: bool = False


def maybe_normalize_json(text_a: str, text_b: str, *, raw: bool = False) -> Tuple[str, str, bool]:
    """Pretty-print both texts if both are valid JSON objects/arrays and raw is False."""
    if raw:
        return text_a, text_b, False
    stripped_a = text_a.strip()
    stripped_b = text_b.strip()
    if not stripped_a or not stripped_b:
        return text_a, text_b, False
    if stripped_a[0] not in "{[" or stripped_b[0] not in "{[":
        return text_a, text_b, False
    try:
        parsed_a = json.loads(stripped_a)
        parsed_b = json.loads(stripped_b)
    except json.JSONDecodeError:
        return text_a, text_b, False
    norm_a = json.dumps(parsed_a, indent=2, sort_keys=True, ensure_ascii=False)
    norm_b = json.dumps(parsed_b, indent=2, sort_keys=True, ensure_ascii=False)
    return norm_a, norm_b, True


def load_text_file(path: str | Path) -> str:
    """Read a UTF-8 text file."""
    return Path(path).read_text(encoding="utf-8")


def compute_diff(
    text_a: str,
    text_b: str,
    *,
    label_a: str = "A",
    label_b: str = "B",
    raw: bool = False,
) -> DiffSummary:
    """Compute similarity, line/word deltas, side-by-side rows, and unified diff."""
    norm_a, norm_b, json_normalized = maybe_normalize_json(text_a, text_b, raw=raw)
    lines_a_list = norm_a.splitlines()
    lines_b_list = norm_b.splitlines()

    matcher = difflib.SequenceMatcher(None, lines_a_list, lines_b_list)
    # Character-level similarity gives a smoother ratio for prose outputs
    char_similarity = difflib.SequenceMatcher(None, norm_a, norm_b).ratio()

    rows: List[DiffRow] = []
    added = 0
    removed = 0
    changed = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                rows.append(
                    DiffRow(
                        tag="equal",
                        left_no=i1 + offset + 1,
                        left_text=lines_a_list[i1 + offset],
                        right_no=j1 + offset + 1,
                        right_text=lines_b_list[j1 + offset],
                    )
                )
        elif tag == "replace":
            span_a = i2 - i1
            span_b = j2 - j1
            paired = min(span_a, span_b)
            changed += paired
            if span_a > paired:
                removed += span_a - paired
            if span_b > paired:
                added += span_b - paired
            max_span = max(span_a, span_b)
            for offset in range(max_span):
                has_a = offset < span_a
                has_b = offset < span_b
                if has_a and has_b:
                    row_tag = "replace"
                elif has_a:
                    row_tag = "delete"
                else:
                    row_tag = "insert"
                rows.append(
                    DiffRow(
                        tag=row_tag,
                        left_no=(i1 + offset + 1) if has_a else None,
                        left_text=lines_a_list[i1 + offset] if has_a else "",
                        right_no=(j1 + offset + 1) if has_b else None,
                        right_text=lines_b_list[j1 + offset] if has_b else "",
                    )
                )
        elif tag == "delete":
            removed += i2 - i1
            for offset in range(i2 - i1):
                rows.append(
                    DiffRow(
                        tag="delete",
                        left_no=i1 + offset + 1,
                        left_text=lines_a_list[i1 + offset],
                        right_no=None,
                        right_text="",
                    )
                )
        elif tag == "insert":
            added += j2 - j1
            for offset in range(j2 - j1):
                rows.append(
                    DiffRow(
                        tag="insert",
                        left_no=None,
                        left_text="",
                        right_no=j1 + offset + 1,
                        right_text=lines_b_list[j1 + offset],
                    )
                )

    unified = tuple(
        difflib.unified_diff(
            lines_a_list,
            lines_b_list,
            fromfile=label_a,
            tofile=label_b,
            lineterm="",
        )
    )

    return DiffSummary(
        label_a=label_a,
        label_b=label_b,
        text_a=norm_a,
        text_b=norm_b,
        identical=(norm_a == norm_b),
        similarity=round(char_similarity, 4),
        lines_a=len(lines_a_list),
        lines_b=len(lines_b_list),
        words_a=len(norm_a.split()),
        words_b=len(norm_b.split()),
        chars_a=len(norm_a),
        chars_b=len(norm_b),
        added_lines=added,
        removed_lines=removed,
        changed_lines=changed,
        rows=tuple(rows),
        unified_lines=unified,
        json_normalized=json_normalized,
    )

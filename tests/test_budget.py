"""Tests for strict token budgeting and progressive compaction."""

from __future__ import annotations

import crashcapsule
from crashcapsule.budget import estimate_tokens


def _deep_recurse(depth: int) -> None:
    big_a = "x" * 200
    big_b = list(range(50))
    big_c = {f"key_{i}": f"value_{i}" * 5 for i in range(20)}
    _ = (big_a, big_b, big_c)
    if depth <= 0:
        critical_num = 1337
        zero_val = 0
        _ = critical_num / zero_val
        return
    _deep_recurse(depth - 1)


def test_budget_enforces_max_tokens_and_preserves_primary_focused_vars() -> None:
    try:
        _deep_recurse(6)
    except ZeroDivisionError as exc:
        cap = crashcapsule.capture_exception(exc, max_tokens=300)

    rendered = cap.to_markdown()
    assert estimate_tokens(rendered) <= 320  # small footer tolerance
    assert cap.truncated is True
    assert "ZeroDivisionError" in rendered
    assert "critical_num" in rendered
    assert "zero_val" in rendered


def test_to_markdown_can_recompact_to_smaller_budget() -> None:
    try:
        _deep_recurse(4)
    except ZeroDivisionError as exc:
        cap = crashcapsule.capture_exception(exc, max_tokens=2000)

    full_md = cap.to_markdown()
    tight_md = cap.to_markdown(max_tokens=250)
    assert len(tight_md) < len(full_md)
    assert "ZeroDivisionError" in tight_md

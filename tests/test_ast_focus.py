"""Tests for AST/tokenizer failing-line variable prioritization."""

from __future__ import annotations

from crashcapsule.ast_focus import analyze_failing_line


def test_analyze_standard_assignment_and_dotted_attrs() -> None:
    focus = analyze_failing_line("    loss = criterion(self.logits, batch.targets) / self.scale")
    assert "criterion" in focus.names
    assert "self" in focus.names
    assert "batch" in focus.names
    assert "self.logits" in focus.dotted_attrs
    assert "batch.targets" in focus.dotted_attrs
    assert "self.scale" in focus.dotted_attrs


def test_analyze_incomplete_multiline_expression_falls_back_to_tokenize() -> None:
    # Unclosed parenthesis cannot parse with ast.parse, must fall back cleanly to tokenize
    focus = analyze_failing_line("    result = process_records(records[idx], self.config.timeout,")
    assert "records" in focus.names
    assert "idx" in focus.names
    assert "self.config.timeout" in focus.dotted_attrs


def test_analyze_comment_or_blank_line() -> None:
    assert analyze_failing_line("   # just a comment").names == ()
    assert analyze_failing_line("   ").names == ()

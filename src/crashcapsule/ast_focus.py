"""AST and tokenizer analysis to prioritize variables referenced on the failing line."""

from __future__ import annotations

import ast
import io
import keyword
import tokenize
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LineFocus:
    """Identifiers and attribute expressions referenced on a failing source line."""

    names: tuple[str, ...]
    dotted_attrs: tuple[str, ...]  # e.g. ("self.timeout", "cfg.max_retries")


def _extract_attr_chain(node: ast.Attribute) -> str | None:
    parts: list[str] = [node.attr]
    cur: ast.expr = node.value
    depth = 0
    while isinstance(cur, ast.Attribute) and depth < 4:
        parts.append(cur.attr)
        cur = cur.value
        depth += 1
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _parse_snippet_ast(source_line: str) -> ast.AST | None:
    stripped = source_line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    for candidate in (stripped, f"({stripped})", f"{stripped}\n    pass"):
        try:
            return ast.parse(candidate, mode="exec")
        except SyntaxError:
            continue
    return None


def analyze_failing_line(source_line: str) -> LineFocus:
    """Extract variable names and dotted attribute paths from a failing source line.

    Uses ``ast.parse`` when possible and gracefully falls back to ``tokenize``
    for partial multi-line expressions.
    """
    names: list[str] = []
    seen_names: set[str] = set()
    attrs: list[str] = []
    seen_attrs: set[str] = set()

    tree = _parse_snippet_ast(source_line)
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id not in seen_names:
                seen_names.add(node.id)
                names.append(node.id)
            elif isinstance(node, ast.Attribute):
                chain = _extract_attr_chain(node)
                if chain is not None and chain not in seen_attrs:
                    seen_attrs.add(chain)
                    attrs.append(chain)
        return LineFocus(names=tuple(names), dotted_attrs=tuple(attrs))

    # Fallback: tokenize raw fragment (handles split multi-line calls/comprehensions).
    # Collect incrementally because EOF in an unclosed paren raises TokenError *after*
    # yielding all tokens from the line.
    tokens: list[tokenize.TokenInfo] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source_line).readline):
            tokens.append(tok)
    except (tokenize.TokenError, IndentationError):
        pass
    except Exception:
        pass

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.type == tokenize.NAME and not keyword.iskeyword(tok.string):
            if tok.string not in seen_names:
                seen_names.add(tok.string)
                names.append(tok.string)
            # Detect dotted chains like self.foo.bar
            chain_parts = [tok.string]
            j = idx
            while (
                j + 2 < len(tokens)
                and tokens[j + 1].string == "."
                and tokens[j + 2].type == tokenize.NAME
            ):
                chain_parts.append(tokens[j + 2].string)
                j += 2
            if len(chain_parts) > 1:
                dotted = ".".join(chain_parts[:4])
                if dotted not in seen_attrs:
                    seen_attrs.add(dotted)
                    attrs.append(dotted)
        idx += 1

    return LineFocus(names=tuple(names), dotted_attrs=tuple(attrs))

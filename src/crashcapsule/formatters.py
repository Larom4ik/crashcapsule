"""Formatters for rendering CrashCapsule instances to LLM-optimized Markdown and JSON."""

from __future__ import annotations

from typing import TYPE_CHECKING

from crashcapsule.budget import apply_token_budget, estimate_tokens

if TYPE_CHECKING:
    from crashcapsule.models import CrashCapsule


def render_markdown_raw(capsule: CrashCapsule) -> str:
    """Render a CrashCapsule to compact, high-signal Markdown without re-budgeting."""
    lines: list[str] = []
    primary = capsule.primary_exception
    header_exc = f"{primary.exc_type}: {primary.message}" if primary.message else primary.exc_type

    lines.append(f"# CrashCapsule `{capsule.capsule_id}`")
    lines.append(f"**Exception:** `{header_exc}`")

    env = capsule.environment
    meta_parts = [
        f"Python {env.python_version}",
        env.platform,
    ]
    if env.git_branch:
        git_str = f"git:{env.git_branch}"
        if env.git_sha:
            git_str += f"@{env.git_sha}"
        meta_parts.append(git_str)
    meta_parts.append(f"at {capsule.created_at}")
    lines.append(f"**Env:** {' | '.join(meta_parts)}")

    if capsule.tags:
        tag_str = ", ".join(f"`{k}={v}`" for k, v in capsule.tags.items())
        lines.append(f"**Tags:** {tag_str}")

    if capsule.test_context:
        nodeid = capsule.test_context.get("nodeid", "")
        lines.append(f"**Pytest:** `{nodeid}`")

    if capsule.request_context:
        req = capsule.request_context
        method = req.get("method", "")
        path = req.get("path", "")
        query = req.get("query_string", "")
        target_path = f"{path}?{query}" if query else path
        lines.append(f"**HTTP Request:** `{method} {target_path}`")
        headers = req.get("headers")
        if isinstance(headers, dict) and headers:
            hdr_preview = ", ".join(f"{k}={v}" for k, v in list(headers.items())[:6])
            lines.append(f"**Headers:** {hdr_preview}")

    # Exception chain & structured error details
    if len(capsule.exception_chain) > 1 or primary.notes or primary.details:
        lines.append("")
        lines.append("## Exception Chain")
        for node in capsule.exception_chain:
            rel = f"[{node.relation}] " if node.relation != "primary" else ""
            msg = f": {node.message}" if node.message else ""
            lines.append(f"- {rel}`{node.exc_type}`{msg}")
            for note in node.notes:
                lines.append(f"  - note: {note}")
            if node.details:
                for dk, dv in list(node.details.items())[:5]:
                    lines.append(f"  - {dk}: `{dv}`")

    # Stack frames
    lines.append("")
    lines.append("## Stack & Runtime State")
    if capsule.collapsed_library_frames > 0 and not any(
        f.collapsed_before > 0 for f in capsule.frames
    ):
        lines.append(f"_({capsule.collapsed_library_frames} outer/library frames collapsed)_")

    for frame in capsule.frames:
        if frame.collapsed_before > 0:
            lines.append(f"_... {frame.collapsed_before} library frames collapsed ..._")
        scope_tag = "user" if frame.is_user_code else "lib"
        lines.append(
            f"### #{frame.index} `{frame.filename}:{frame.lineno}` "
            f"in `{frame.function}` [{scope_tag}]"
        )
        if frame.code_context:
            lines.append("```python")
            for cl in frame.code_context:
                marker = ">" if cl.is_error_line else " "
                lines.append(f"{marker} {cl.lineno:>4} | {cl.text}")
            lines.append("```")

        if frame.locals:
            lines.append("**Locals:**")
            for var in frame.locals.values():
                star = "★ " if var.focused else ""
                lines.append(f"- {star}`{var.name}` (`{var.type_name}`): `{var.summary}`")

    if capsule.extra:
        lines.append("")
        lines.append("## Extra Context")
        for k, v in capsule.extra.items():
            lines.append(f"- `{k}`: `{v}`")

    # Footer with budget & redaction audit
    footer_parts: list[str] = []
    if capsule.redaction.total > 0:
        footer_parts.append(f"redacted={capsule.redaction.total} secrets")
    if capsule.truncated:
        footer_parts.append("truncated=true")
    est = capsule.token_estimate or estimate_tokens("\n".join(lines))
    footer_parts.append(f"~{est}/{capsule.max_tokens} tokens")
    lines.append("")
    lines.append("---")
    lines.append(f"_{' | '.join(footer_parts)}_")

    return "\n".join(lines)


def format_markdown(capsule: CrashCapsule, *, max_tokens: int | None = None) -> str:
    """Render a CrashCapsule to Markdown, optionally compacting to a new token limit."""
    if max_tokens is not None and max_tokens < (capsule.token_estimate or capsule.max_tokens):
        compacted = apply_token_budget(capsule, max_tokens, in_place=False)
        return render_markdown_raw(compacted)
    rendered = render_markdown_raw(capsule)
    if max_tokens is not None and estimate_tokens(rendered) > max_tokens:
        compacted = apply_token_budget(capsule, max_tokens, in_place=False)
        return render_markdown_raw(compacted)
    return rendered

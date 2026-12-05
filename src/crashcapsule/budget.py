"""Token estimation and progressive priority packing under a strict token budget."""

from __future__ import annotations

import copy
import math
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from crashcapsule.models import CrashCapsule, FrameSnapshot

_TIKTOKEN_ENCODER: Any | None = None
_TIKTOKEN_CHECKED = False


def estimate_tokens(text: str) -> int:
    """Estimate LLM token count accurately with zero mandatory dependencies.

    Uses ``tiktoken`` (cl100k_base) if already installed; otherwise applies a
    calibrated character/whitespace heuristic tuned for Python code and Markdown.
    """
    if not text:
        return 0

    global _TIKTOKEN_CHECKED, _TIKTOKEN_ENCODER
    if not _TIKTOKEN_CHECKED:
        _TIKTOKEN_CHECKED = True
        try:
            if "tiktoken" in sys.modules:
                _TIKTOKEN_ENCODER = sys.modules["tiktoken"].get_encoding("cl100k_base")
        except Exception:
            _TIKTOKEN_ENCODER = None

    if _TIKTOKEN_ENCODER is not None:
        try:
            return len(_TIKTOKEN_ENCODER.encode(text, disallowed_special=()))
        except Exception:
            pass

    # Calibrated code+markdown heuristic (~3.5 chars per token on average, conservative)
    return max(1, math.ceil(len(text) / 3.5))


def _trim_summary(text: str, max_len: int) -> tuple[str, bool]:
    if len(text) <= max_len:
        return text, False
    cut = max(max_len - 12, 8)
    return f"{text[:cut]}...[trimmed]", True


def _identify_primary_frame_index(frames: list[FrameSnapshot]) -> int:
    for idx in range(len(frames) - 1, -1, -1):
        if frames[idx].is_user_code:
            return idx
    return len(frames) - 1


def apply_token_budget(
    capsule: CrashCapsule,
    max_tokens: int,
    *,
    in_place: bool = True,
) -> CrashCapsule:
    """Progressively compact a capsule so its Markdown rendering fits within ``max_tokens``.

    Preserves the highest-signal diagnostics first:
    1. Exception chain & message
    2. Innermost user frame + failing line + AST-focused variables
    3. Remaining user frames & code snippets
    4. Non-focused local variables
    """
    from crashcapsule.formatters import render_markdown_raw

    target = capsule if in_place else copy.deepcopy(capsule)
    target.max_tokens = max_tokens

    def _measure() -> int:
        return estimate_tokens(render_markdown_raw(target))

    tokens = _measure()
    if tokens <= max_tokens:
        target.token_estimate = tokens
        return target

    primary_idx = _identify_primary_frame_index(target.frames)

    # Stage 1: Drop detailed sub-dicts and shorten non-focused local summaries
    for frame in target.frames:
        for var in frame.locals.values():
            if not var.focused:
                if var.details:
                    var.details.clear()
                short, trimmed = _trim_summary(var.summary, 90)
                if trimmed:
                    var.summary = short
                    var.truncated = True
                    target.truncated = True

    tokens = _measure()
    if tokens <= max_tokens:
        target.token_estimate = tokens
        return target

    # Stage 2: Drop non-focused locals from outer (non-primary) frames
    for idx, frame in enumerate(target.frames):
        if idx == primary_idx:
            continue
        focused_only = {k: v for k, v in frame.locals.items() if v.focused}
        if len(focused_only) < len(frame.locals):
            frame.locals = focused_only
            target.truncated = True

    tokens = _measure()
    if tokens <= max_tokens:
        target.token_estimate = tokens
        return target

    # Stage 3: Shrink outer frame code snippets to only the error line
    for idx, frame in enumerate(target.frames):
        if idx == primary_idx:
            continue
        error_only = [line for line in frame.code_context if line.is_error_line]
        if error_only and len(error_only) < len(frame.code_context):
            frame.code_context = error_only
            target.truncated = True

    tokens = _measure()
    if tokens <= max_tokens:
        target.token_estimate = tokens
        return target

    # Stage 4: Drop non-focused locals from primary frame (keeping AST-focused vars!)
    if 0 <= primary_idx < len(target.frames):
        pframe = target.frames[primary_idx]
        focused_only = {k: v for k, v in pframe.locals.items() if v.focused}
        if focused_only and len(focused_only) < len(pframe.locals):
            pframe.locals = focused_only
            target.truncated = True
        elif not focused_only and len(pframe.locals) > 4:
            # Keep first 4 locals if AST found no names
            kept_keys = list(pframe.locals.keys())[:4]
            pframe.locals = {k: pframe.locals[k] for k in kept_keys}
            target.truncated = True

    tokens = _measure()
    if tokens <= max_tokens:
        target.token_estimate = tokens
        return target

    # Stage 5: Drop outermost frames while keeping the primary frame and innermost frame
    while len(target.frames) > 2 and tokens > max_tokens:
        drop_idx = 0
        if drop_idx == primary_idx:
            drop_idx = 1
        target.frames.pop(drop_idx)
        target.collapsed_library_frames += 1
        target.truncated = True
        primary_idx = _identify_primary_frame_index(target.frames)
        tokens = _measure()

    # Stage 6: Tighten remaining variable summaries and extra metadata
    if tokens > max_tokens:
        if target.extra:
            target.extra = {"note": "trimmed to fit token budget"}
            target.truncated = True
        for frame in target.frames:
            for var in frame.locals.values():
                var.details.clear()
                short, trimmed = _trim_summary(var.summary, 64)
                if trimmed:
                    var.summary = short
                    var.truncated = True
                    target.truncated = True
        tokens = _measure()

    # Stage 7: Final guard on long exception messages
    if tokens > max_tokens and target.exception_chain:
        for node in target.exception_chain:
            short, trimmed = _trim_summary(node.message, 160)
            if trimmed:
                node.message = short
                target.truncated = True
            node.details.clear()
        tokens = _measure()

    target.token_estimate = tokens
    return target

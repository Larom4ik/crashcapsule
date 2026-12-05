"""Built-in and Python standard-library object summarizers with cycle & fault safety."""

from __future__ import annotations

import dataclasses
import datetime
import enum
import inspect
import math
import pathlib
import re
import types
from collections.abc import Mapping
from typing import Any

from crashcapsule.summarizers import SummarizeContext, safe_type_name, summarize_value


def _is_namedtuple_instance(obj: Any) -> bool:
    return (
        isinstance(obj, tuple)
        and hasattr(type(obj), "_fields")
        and isinstance(getattr(type(obj), "_fields", None), tuple)
    )


def _safe_len(obj: Any) -> int | None:
    try:
        return len(obj)
    except Exception:
        return None


def _summarize_scalar(obj: Any, ctx: SummarizeContext) -> tuple[str, dict[str, Any], bool] | None:
    if obj is None:
        return "None", {}, False
    if isinstance(obj, bool):
        return repr(obj), {}, False
    if isinstance(obj, int):
        text = str(obj)
        if len(text) > 64:
            return f"{text[:24]}...({len(text)} digits)", {"digits": len(text)}, True
        return text, {}, False
    if isinstance(obj, float):
        if math.isnan(obj):
            return "float('nan')", {"special": "nan"}, False
        if math.isinf(obj):
            return "float('inf')" if obj > 0 else "float('-inf')", {"special": "inf"}, False
        return repr(obj), {}, False
    if isinstance(obj, complex):
        return repr(obj), {}, False
    if isinstance(obj, str):
        cleaned, truncated = ctx.truncate_str(obj)
        if "[REDACTED" in cleaned and cleaned.startswith("[REDACTED"):
            return cleaned, {"length": len(obj)}, truncated
        return f"{cleaned!r} (len={len(obj)})" if truncated else repr(cleaned), {}, truncated
    if isinstance(obj, (bytes, bytearray)):
        preview_hex = bytes(obj[:16]).hex()
        truncated = len(obj) > 16
        suffix = "..." if truncated else ""
        return (
            f"<{type(obj).__name__} len={len(obj)} hex={preview_hex}{suffix}>",
            {"length": len(obj)},
            truncated,
        )
    if isinstance(obj, memoryview):
        try:
            return (
                f"<memoryview shape={obj.shape} format={obj.format!r} nbytes={obj.nbytes}>",
                {"nbytes": obj.nbytes},
                False,
            )
        except Exception:
            return "<memoryview (released)>", {}, False
    if isinstance(obj, enum.Enum):
        return f"{type(obj).__name__}.{obj.name} ({obj.value!r})", {}, False
    if isinstance(obj, pathlib.PurePath):
        cleaned, truncated = ctx.truncate_str(str(obj))
        return f"{type(obj).__name__}({cleaned!r})", {}, truncated
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time, datetime.timedelta)):
        return (
            f"{type(obj).__name__}({obj.isoformat() if hasattr(obj, 'isoformat') else str(obj)})",
            {},
            False,
        )
    if isinstance(obj, re.Pattern):
        cleaned, truncated = ctx.truncate_str(str(obj.pattern), max_len=120)
        return f"re.Pattern({cleaned!r})", {}, truncated
    return None


def _summarize_unconsumed(obj: Any) -> tuple[str, dict[str, Any], bool] | None:
    """Never consume generators, iterators, or coroutines."""
    if inspect.isgenerator(obj):
        name = getattr(obj, "__qualname__", getattr(obj, "__name__", "generator"))
        return f"<generator {name} (not consumed)>", {}, False
    if inspect.isasyncgen(obj):
        name = getattr(obj, "__qualname__", getattr(obj, "__name__", "async_generator"))
        return f"<async_generator {name} (not consumed)>", {}, False
    if inspect.iscoroutine(obj):
        name = getattr(obj, "__qualname__", getattr(obj, "__name__", "coroutine"))
        return f"<coroutine {name} (not awaited)>", {}, False
    if isinstance(obj, types.ModuleType):
        return f"<module {obj.__name__!r}>", {}, False
    if inspect.isclass(obj):
        return f"<class {safe_type_name(obj)!r}>", {}, False
    if inspect.isfunction(obj) or inspect.ismethod(obj) or inspect.isbuiltin(obj):
        name = getattr(obj, "__qualname__", getattr(obj, "__name__", "callable"))
        return f"<callable {name}>", {}, False
    # Check generic iterators that are not sequences/mappings/sets/strings
    if hasattr(obj, "__next__") and callable(getattr(type(obj), "__next__", None)):
        return f"<iterator {safe_type_name(obj)} (not consumed)>", {}, False
    return None


def summarize_builtin(obj: Any, ctx: SummarizeContext) -> tuple[str, dict[str, Any], bool]:
    """Summarize standard Python objects safely with depth and cycle guards."""
    scalar = _summarize_scalar(obj, ctx)
    if scalar is not None:
        return scalar

    unconsumed = _summarize_unconsumed(obj)
    if unconsumed is not None:
        return unconsumed

    if isinstance(obj, BaseException):
        msg, truncated = ctx.truncate_str(str(obj), max_len=180)
        return f"{type(obj).__name__}({msg!r})", {}, truncated

    obj_id = id(obj)
    if obj_id in ctx.seen_ids:
        return f"<circular {safe_type_name(obj)}>", {}, False

    if ctx.depth >= ctx.config.max_depth:
        length = _safe_len(obj)
        if length is not None:
            return f"<{safe_type_name(obj)} len={length} (max depth)>", {"length": length}, True
        return f"<{safe_type_name(obj)} (max depth)>", {}, True

    ctx.seen_ids.add(obj_id)
    try:
        return _summarize_container_or_object(obj, ctx)
    finally:
        ctx.seen_ids.discard(obj_id)


def _summarize_container_or_object(
    obj: Any,
    ctx: SummarizeContext,
) -> tuple[str, dict[str, Any], bool]:
    child_ctx = ctx.child()
    max_items = ctx.config.max_items

    # NamedTuple (check before plain tuple)
    if _is_namedtuple_instance(obj):
        fields: tuple[str, ...] = getattr(type(obj), "_fields", ())
        parts: list[str] = []
        truncated = len(fields) > max_items
        for field_name in fields[:max_items]:
            if ctx.config.redact_secrets and ctx.redactor.is_secret_key(field_name):
                parts.append(f"{field_name}={ctx.redactor.redact_key_value(field_name)}")
            else:
                val_str, _, val_trunc = summarize_value(getattr(obj, field_name), child_ctx)
                truncated = truncated or val_trunc
                parts.append(f"{field_name}={val_str}")
        if len(fields) > max_items:
            parts.append(f"...+{len(fields) - max_items} fields")
        return f"{type(obj).__name__}({', '.join(parts)})", {"fields": len(fields)}, truncated

    # Sequences: list, tuple, set, frozenset
    if isinstance(obj, (list, tuple, set, frozenset)):
        total = len(obj)
        items_preview: list[str] = []
        truncated = total > max_items
        for idx, item in enumerate(obj):
            if idx >= max_items:
                break
            val_str, _, val_trunc = summarize_value(item, child_ctx)
            truncated = truncated or val_trunc
            items_preview.append(val_str)
        if total > max_items:
            items_preview.append(f"...+{total - max_items} more")
        open_ch, close_ch = (
            ("[", "]")
            if isinstance(obj, list)
            else ("(", ")")
            if isinstance(obj, tuple)
            else ("{", "}")
        )
        prefix = "frozenset(" if isinstance(obj, frozenset) else ""
        suffix = ")" if isinstance(obj, frozenset) else ""
        rendered = f"{prefix}{open_ch}{', '.join(items_preview)}{close_ch}{suffix}"
        if total > max_items:
            rendered = f"{rendered} (len={total})"
        return rendered, {"length": total}, truncated

    # Mappings (dict, MappingProxyType, UserDict, etc.)
    if isinstance(obj, Mapping):
        total = _safe_len(obj) or 0
        entries: list[str] = []
        truncated = total > max_items
        try:
            for count, (k, v) in enumerate(obj.items()):
                if count >= max_items:
                    truncated = True
                    break
                key_str = str(k)
                if ctx.config.redact_secrets and ctx.redactor.is_secret_key(key_str):
                    entries.append(f"{k!r}: {ctx.redactor.redact_key_value(key_str)}")
                else:
                    val_str, _, val_trunc = summarize_value(v, child_ctx)
                    truncated = truncated or val_trunc
                    entries.append(f"{k!r}: {val_str}")
        except Exception as exc:
            return f"<{safe_type_name(obj)} items error: {type(exc).__name__}>", {}, False
        if total > max_items:
            entries.append(f"...+{total - max_items} keys")
        return f"{{{', '.join(entries)}}}", {"length": total}, truncated

    # Dataclasses
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        dc_fields = dataclasses.fields(obj)
        parts = []
        truncated = len(dc_fields) > max_items
        for f in dc_fields[:max_items]:
            if ctx.config.redact_secrets and ctx.redactor.is_secret_key(f.name):
                parts.append(f"{f.name}={ctx.redactor.redact_key_value(f.name)}")
                continue
            try:
                val = getattr(obj, f.name)
                val_str, _, val_trunc = summarize_value(val, child_ctx)
                truncated = truncated or val_trunc
            except Exception as exc:
                val_str = f"<error: {type(exc).__name__}>"
            parts.append(f"{f.name}={val_str}")
        if len(dc_fields) > max_items:
            parts.append(f"...+{len(dc_fields) - max_items} fields")
        return f"{type(obj).__name__}({', '.join(parts)})", {}, truncated

    # Generic Python object: inspect __dict__ safely before touching __repr__
    return _summarize_generic_object(obj, ctx, child_ctx)


def _summarize_generic_object(
    obj: Any,
    ctx: SummarizeContext,
    child_ctx: SummarizeContext,
) -> tuple[str, dict[str, Any], bool]:
    type_name = safe_type_name(obj)
    # Try safe __dict__ inspection first so we never execute custom __repr__ side effects
    try:
        raw_dict = object.__getattribute__(obj, "__dict__")
    except Exception:
        raw_dict = None

    if isinstance(raw_dict, dict) and raw_dict:
        max_attrs = min(ctx.config.max_items, 6)
        attr_parts: list[str] = []
        public_keys = [k for k in raw_dict if not str(k).startswith("_")]
        keys_to_show = public_keys if public_keys else list(raw_dict.keys())
        truncated = len(keys_to_show) > max_attrs
        for k in keys_to_show[:max_attrs]:
            key_str = str(k)
            if ctx.config.redact_secrets and ctx.redactor.is_secret_key(key_str):
                attr_parts.append(f"{key_str}={ctx.redactor.redact_key_value(key_str)}")
            else:
                val_str, _, val_trunc = summarize_value(raw_dict[k], child_ctx)
                truncated = truncated or val_trunc
                attr_parts.append(f"{key_str}={val_str}")
        if len(keys_to_show) > max_attrs:
            attr_parts.append(f"...+{len(keys_to_show) - max_attrs} attrs")
        return f"<{type_name} {', '.join(attr_parts)}>", {}, truncated

    # Fallback: guarded repr (isolated against hostile __repr__)
    try:
        raw_repr = repr(obj)
    except Exception as exc:
        return f"<Uninspectable {type_name}: __repr__ raised {type(exc).__name__}>", {}, False

    cleaned, truncated = ctx.truncate_str(raw_repr)
    return cleaned, {}, truncated

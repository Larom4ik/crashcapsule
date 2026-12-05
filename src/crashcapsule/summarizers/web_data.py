"""Zero-import summarizers for Pydantic models/errors, HTTP clients, and SQL errors."""

from __future__ import annotations

from typing import Any

from crashcapsule.summarizers import SummarizeContext, has_mro_match, summarize_value

_PYDANTIC_MODEL = frozenset({"BaseModel"})
_PYDANTIC_VALIDATION_ERROR = frozenset({"ValidationError"})
_HTTP_RESPONSE = frozenset({"Response"})
_HTTP_REQUEST = frozenset({"Request", "PreparedRequest"})


def _summarize_pydantic_model(obj: Any, ctx: SummarizeContext) -> tuple[str, dict[str, Any], bool]:
    cls_name = type(obj).__name__
    raw_fields: dict[str, Any] = {}
    if hasattr(obj, "model_dump"):
        # Shallow field access via __dict__ avoids triggering arbitrary serializers
        raw_fields = dict(getattr(obj, "__dict__", {}))
    elif hasattr(obj, "__dict__"):
        raw_fields = dict(obj.__dict__)

    child_ctx = ctx.child()
    max_items = ctx.config.max_items
    parts: list[str] = []
    keys = [k for k in raw_fields if not str(k).startswith("_")]
    truncated = len(keys) > max_items
    for k in keys[:max_items]:
        if ctx.config.redact_secrets and ctx.redactor.is_secret_key(k):
            parts.append(f"{k}={ctx.redactor.redact_key_value(k)}")
        else:
            val_str, _, val_trunc = summarize_value(raw_fields[k], child_ctx)
            truncated = truncated or val_trunc
            parts.append(f"{k}={val_str}")
    if len(keys) > max_items:
        parts.append(f"...+{len(keys) - max_items} fields")
    return f"{cls_name}({', '.join(parts)})", {"model": cls_name}, truncated


def _summarize_pydantic_validation_error(
    obj: Any,
    ctx: SummarizeContext,
) -> tuple[str, dict[str, Any], bool]:
    errors_out: list[dict[str, Any]] = []
    raw_errors = obj.errors() if callable(getattr(obj, "errors", None)) else []
    max_errs = min(ctx.config.max_items, 8)
    for err in raw_errors[:max_errs]:
        loc = ".".join(str(p) for p in err.get("loc", ()))
        err_type = str(err.get("type", ""))
        msg = ctx.redactor.redact_text(str(err.get("msg", "")))
        entry: dict[str, Any] = {"loc": loc, "type": err_type, "msg": msg}
        if "input" in err:
            if ctx.config.redact_secrets and loc and ctx.redactor.is_secret_key(loc.split(".")[-1]):
                entry["input"] = ctx.redactor.redact_key_value(loc)
            else:
                inp_str, _ = ctx.truncate_str(repr(err["input"]), max_len=80)
                entry["input"] = inp_str
        errors_out.append(entry)

    total = len(raw_errors)
    summary_items = [f"{e['loc']}: {e['msg']} ({e['type']})" for e in errors_out[:3]]
    more = f" (+{total - 3} more)" if total > 3 else ""
    summary = f"ValidationError({total} errors: {'; '.join(summary_items)}{more})"
    return summary, {"error_count": total, "errors": errors_out}, total > max_errs


def _sanitize_headers(headers: Any, ctx: SummarizeContext) -> dict[str, str]:
    safe: dict[str, str] = {}
    try:
        items = list(headers.items())
    except Exception:
        return safe
    for k, v in items[:12]:
        k_str = str(k)
        if ctx.config.redact_secrets and ctx.redactor.is_secret_key(k_str):
            safe[k_str] = ctx.redactor.redact_key_value(k_str)
        else:
            val_str, _ = ctx.truncate_str(str(v), max_len=80)
            safe[k_str] = val_str
    return safe


def _summarize_http_response(obj: Any, ctx: SummarizeContext) -> tuple[str, dict[str, Any], bool]:
    status = getattr(obj, "status_code", "?")
    raw_url = str(getattr(obj, "url", ""))
    safe_url = ctx.redactor.redact_url(raw_url)
    headers = _sanitize_headers(getattr(obj, "headers", {}), ctx)
    content_type = headers.get("content-type") or headers.get("Content-Type") or ""

    body_preview = ""
    try:
        # Only peek already-loaded text without forcing streaming network reads
        if hasattr(obj, "_content") and obj._content is not None:
            raw_text = obj.text
            body_preview, _ = ctx.truncate_str(raw_text, max_len=140)
    except Exception:
        body_preview = "<unreadable body>"

    details: dict[str, Any] = {
        "status_code": status,
        "url": safe_url,
        "headers": headers,
    }
    if body_preview:
        details["body_preview"] = body_preview

    ct_part = f" content_type={content_type!r}" if content_type else ""
    body_part = f" body={body_preview!r}" if body_preview else ""
    summary = f"HTTPResponse(status={status}, url={safe_url!r}{ct_part}{body_part})"
    return summary, details, bool(body_preview)


def _summarize_http_request(obj: Any, ctx: SummarizeContext) -> tuple[str, dict[str, Any], bool]:
    method = str(getattr(obj, "method", "?"))
    raw_url = str(getattr(obj, "url", ""))
    safe_url = ctx.redactor.redact_url(raw_url)
    headers = _sanitize_headers(getattr(obj, "headers", {}), ctx)
    details: dict[str, Any] = {
        "method": method,
        "url": safe_url,
        "headers": headers,
    }
    return f"HTTPRequest({method} {safe_url!r})", details, False


def try_summarize_web_data(
    obj: Any,
    ctx: SummarizeContext,
) -> tuple[str, dict[str, Any], bool] | None:
    """Summarize Pydantic models/errors and httpx/requests objects without imports."""
    if has_mro_match(obj, "pydantic", _PYDANTIC_MODEL):
        return _summarize_pydantic_model(obj, ctx)
    if has_mro_match(obj, "pydantic", _PYDANTIC_VALIDATION_ERROR) or has_mro_match(
        obj, "pydantic_core", _PYDANTIC_VALIDATION_ERROR
    ):
        return _summarize_pydantic_validation_error(obj, ctx)
    if has_mro_match(obj, "httpx", _HTTP_RESPONSE) or has_mro_match(
        obj, "requests", _HTTP_RESPONSE
    ):
        return _summarize_http_response(obj, ctx)
    if has_mro_match(obj, "httpx", _HTTP_REQUEST) or has_mro_match(obj, "requests", _HTTP_REQUEST):
        return _summarize_http_request(obj, ctx)
    return None

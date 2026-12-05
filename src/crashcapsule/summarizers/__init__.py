"""Pluggable, zero-import, fault-isolated object summarization registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from crashcapsule.models import VarSummary

if TYPE_CHECKING:
    from crashcapsule.config import CapsuleConfig
    from crashcapsule.redaction import SecretRedactor

CustomSummarizer = Callable[[Any, "SummarizeContext"], dict[str, Any] | str]

_CUSTOM_SUMMARIZERS: list[tuple[type[Any], CustomSummarizer]] = []


def register_summarizer(
    target_type: type[Any],
    func: CustomSummarizer,
) -> CustomSummarizer:
    """Register a custom summarizer for ``target_type`` (checked before built-ins)."""
    # Replace existing entry for the exact same type if present
    for idx, (existing_type, _) in enumerate(_CUSTOM_SUMMARIZERS):
        if existing_type is target_type:
            _CUSTOM_SUMMARIZERS[idx] = (target_type, func)
            return func
    _CUSTOM_SUMMARIZERS.insert(0, (target_type, func))
    return func


def unregister_summarizer(target_type: type[Any]) -> None:
    """Remove a previously registered custom summarizer."""
    _CUSTOM_SUMMARIZERS[:] = [(t, f) for t, f in _CUSTOM_SUMMARIZERS if t is not target_type]


def clear_custom_summarizers() -> None:
    """Remove all custom summarizers (useful in tests)."""
    _CUSTOM_SUMMARIZERS.clear()


def safe_type_name(obj: Any) -> str:
    """Return a clean qualified type name without triggering custom descriptors."""
    try:
        cls = type(obj)
        module = getattr(cls, "__module__", "")
        qualname = getattr(cls, "__qualname__", getattr(cls, "__name__", "unknown"))
        if module and module != "builtins":
            return f"{module}.{qualname}"
        return str(qualname)
    except Exception:
        return "unknown"


def has_mro_match(obj: Any, module_prefix: str, class_names: frozenset[str]) -> bool:
    """Detect third-party types via MRO inspection without importing their modules."""
    try:
        for cls in type(obj).__mro__:
            mod = getattr(cls, "__module__", "") or ""
            name = getattr(cls, "__name__", "")
            if name in class_names and (
                mod == module_prefix or mod.startswith(f"{module_prefix}.")
            ):
                return True
    except Exception:
        return False
    return False


@dataclass(slots=True)
class SummarizeContext:
    """Execution state threaded through recursive object summarization."""

    config: CapsuleConfig
    redactor: SecretRedactor
    depth: int = 0
    seen_ids: set[int] = field(default_factory=set)

    def child(self) -> SummarizeContext:
        return SummarizeContext(
            config=self.config,
            redactor=self.redactor,
            depth=self.depth + 1,
            seen_ids=self.seen_ids,
        )

    def truncate_str(self, text: str, max_len: int | None = None) -> tuple[str, bool]:
        limit = max_len if max_len is not None else self.config.max_string_length
        cleaned = self.redactor.redact_text(text)
        if len(cleaned) <= limit:
            return cleaned, False
        head = max(limit - 20, 8)
        omitted = len(cleaned) - head
        return f"{cleaned[:head]}...<+{omitted} chars>", True


def summarize_variable(
    name: str,
    obj: Any,
    ctx: SummarizeContext,
    *,
    focused: bool = False,
) -> VarSummary:
    """Summarize a named local variable with secret key checks and fault isolation."""
    type_name = safe_type_name(obj)

    if ctx.config.redact_secrets and ctx.redactor.is_secret_key(name):
        placeholder = ctx.redactor.redact_key_value(name)
        return VarSummary(
            name=name,
            type_name=type_name,
            summary=placeholder,
            focused=focused,
            redacted=True,
        )

    try:
        summary_str, details, truncated = summarize_value(obj, ctx)
    except Exception as exc:  # pragma: no cover - ultimate safety net
        summary_str = f"<Uninspectable {type_name}: {type(exc).__name__}>"
        details = {}
        truncated = False

    redacted = "[REDACTED" in summary_str
    return VarSummary(
        name=name,
        type_name=type_name,
        summary=summary_str,
        focused=focused,
        details=details,
        redacted=redacted,
        truncated=truncated,
    )


def summarize_value(obj: Any, ctx: SummarizeContext) -> tuple[str, dict[str, Any], bool]:
    """Dispatch an arbitrary Python object to the best matching summarizer."""
    from crashcapsule.summarizers.builtin import summarize_builtin
    from crashcapsule.summarizers.numeric import try_summarize_numeric
    from crashcapsule.summarizers.tabular import try_summarize_tabular
    from crashcapsule.summarizers.web_data import try_summarize_web_data

    # 1. User-registered custom summarizers take top priority
    for target_type, custom_fn in _CUSTOM_SUMMARIZERS:
        try:
            if isinstance(obj, target_type):
                custom_res = custom_fn(obj, ctx)
                if isinstance(custom_res, str):
                    cleaned, truncated = ctx.truncate_str(custom_res)
                    return cleaned, {}, truncated
                if isinstance(custom_res, dict):
                    sanitized = ctx.redactor.redact_mapping(custom_res)
                    summary_str, truncated = ctx.truncate_str(str(sanitized))
                    return summary_str, sanitized, truncated
        except Exception as exc:
            return (
                f"<CustomSummarizer error for {safe_type_name(obj)}: {type(exc).__name__}>",
                {},
                False,
            )

    # 2. Specialized third-party summarizers (zero-import duck/MRO detection)
    for handler in (try_summarize_numeric, try_summarize_tabular, try_summarize_web_data):
        try:
            result = handler(obj, ctx)
            if result is not None:
                return result
        except Exception as exc:
            return f"<Summarizer error for {safe_type_name(obj)}: {type(exc).__name__}>", {}, False

    # 3. Builtin / stdlib / generic fallback
    return summarize_builtin(obj, ctx)


__all__ = [
    "CustomSummarizer",
    "SummarizeContext",
    "clear_custom_summarizers",
    "has_mro_match",
    "register_summarizer",
    "safe_type_name",
    "summarize_value",
    "summarize_variable",
    "unregister_summarizer",
]

"""CrashCapsule: LLM-native, secret-redacted Python crash capsules & MCP postmortem server."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from crashcapsule.capture import capture_exception, safe_capture_exception
from crashcapsule.config import CapsuleConfig
from crashcapsule.hooks import (
    capture,
    get_active_config,
    install,
    install_asyncio_hook,
    is_installed,
    uninstall,
    watch,
)
from crashcapsule.integrations.asgi import CrashCapsuleASGIMiddleware
from crashcapsule.integrations.wsgi import CrashCapsuleWSGIMiddleware
from crashcapsule.models import (
    SCHEMA_VERSION,
    CodeLine,
    CrashCapsule,
    EnvironmentInfo,
    ExceptionNode,
    FrameSnapshot,
    RedactionReport,
    VarSummary,
)
from crashcapsule.storage import CapsuleIndexEntry, CapsuleStore, diff_capsules
from crashcapsule.summarizers import (
    CustomSummarizer,
    SummarizeContext,
    register_summarizer,
    unregister_summarizer,
)

if TYPE_CHECKING:
    from collections.abc import Callable

__version__ = "0.1.0"


def summarizer(target_type: type[Any]) -> Callable[[CustomSummarizer], CustomSummarizer]:
    """Decorator to register a custom object summarizer for ``target_type``.

    Example::

        @crashcapsule.summarizer(Order)
        def summarize_order(order: Order, ctx: SummarizeContext) -> dict[str, Any]:
            return {"id": order.id, "total": order.total}
    """

    def _decorator(func: CustomSummarizer) -> CustomSummarizer:
        return register_summarizer(target_type, func)

    return _decorator


__all__ = [
    "SCHEMA_VERSION",
    "CapsuleConfig",
    "CapsuleIndexEntry",
    "CapsuleStore",
    "CodeLine",
    "CrashCapsule",
    "CrashCapsuleASGIMiddleware",
    "CrashCapsuleWSGIMiddleware",
    "CustomSummarizer",
    "EnvironmentInfo",
    "ExceptionNode",
    "FrameSnapshot",
    "RedactionReport",
    "SummarizeContext",
    "VarSummary",
    "__version__",
    "capture",
    "capture_exception",
    "diff_capsules",
    "get_active_config",
    "install",
    "install_asyncio_hook",
    "is_installed",
    "register_summarizer",
    "safe_capture_exception",
    "summarizer",
    "uninstall",
    "unregister_summarizer",
    "watch",
]

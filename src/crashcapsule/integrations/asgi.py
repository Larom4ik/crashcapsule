"""Zero-dependency ASGI 3.0 middleware (compatible with FastAPI, Starlette, Litestar)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from crashcapsule.capture import safe_capture_exception
from crashcapsule.hooks import get_active_config
from crashcapsule.redaction import SecretRedactor
from crashcapsule.storage import CapsuleStore

if TYPE_CHECKING:
    from crashcapsule.config import CapsuleConfig

ASGIApp = Callable[
    [dict[str, Any], Callable[..., Awaitable[Any]], Callable[..., Awaitable[Any]]], Awaitable[None]
]


def _extract_asgi_request(scope: dict[str, Any], config: CapsuleConfig) -> dict[str, Any]:
    redactor = SecretRedactor(config)
    method = str(scope.get("method", ""))
    path = str(scope.get("path", ""))
    raw_query = scope.get("query_string", b"")
    query_str = (
        raw_query.decode("latin-1", errors="replace")
        if isinstance(raw_query, (bytes, bytearray))
        else str(raw_query)
    )

    # Mask secret query parameters via URL redactor
    if query_str:
        masked_url = redactor.redact_url(f"http://local{path}?{query_str}")
        query_str = masked_url.split("?", 1)[1] if "?" in masked_url else ""

    headers: dict[str, str] = {}
    for raw_k, raw_v in scope.get("headers", ()):
        k = (
            raw_k.decode("latin-1", errors="replace")
            if isinstance(raw_k, (bytes, bytearray))
            else str(raw_k)
        )
        v = (
            raw_v.decode("latin-1", errors="replace")
            if isinstance(raw_v, (bytes, bytearray))
            else str(raw_v)
        )
        if config.redact_secrets and redactor.is_secret_key(k):
            headers[k] = redactor.redact_key_value(k)
        else:
            headers[k] = redactor.redact_text(v[:120])

    req: dict[str, Any] = {
        "protocol": "asgi",
        "method": method,
        "path": path,
        "query_string": query_str,
        "headers": headers,
    }
    client = scope.get("client")
    if isinstance(client, (tuple, list)) and client and not config.redact_pii:
        req["client_host"] = str(client[0])
    return req


class CrashCapsuleASGIMiddleware:
    """ASGI 3.0 middleware that captures a CrashCapsule on unhandled HTTP exceptions.

    Usage with FastAPI / Starlette::

        app.add_middleware(CrashCapsuleASGIMiddleware)
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        config: CapsuleConfig | None = None,
        save: bool = True,
    ) -> None:
        self.app = app
        self.config = config
        self.save = save
        self.last_capsule_id: str | None = None

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[..., Awaitable[Any]],
        send: Callable[..., Awaitable[Any]],
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        try:
            await self.app(scope, receive, send)
        except BaseException as exc:
            cfg = self.config if self.config is not None else get_active_config()
            req_ctx = _extract_asgi_request(scope, cfg)
            capsule = safe_capture_exception(
                exc,
                config=cfg,
                tags={"source": "asgi", "method": str(req_ctx.get("method", ""))},
                request_context=req_ctx,
            )
            if capsule is not None:
                self.last_capsule_id = capsule.capsule_id
                if self.save:
                    store = CapsuleStore(cfg.store_dir, max_stored=cfg.max_stored)
                    store.save(capsule)
            raise

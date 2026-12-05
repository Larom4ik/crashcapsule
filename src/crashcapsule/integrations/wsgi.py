"""Zero-dependency WSGI middleware (compatible with Flask, Django, Bottle)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

from crashcapsule.capture import safe_capture_exception
from crashcapsule.hooks import get_active_config
from crashcapsule.redaction import SecretRedactor
from crashcapsule.storage import CapsuleStore

if TYPE_CHECKING:
    from crashcapsule.config import CapsuleConfig

WSGIApp = Callable[[dict[str, Any], Callable[..., Any]], Iterable[bytes]]


def _extract_wsgi_request(environ: dict[str, Any], config: CapsuleConfig) -> dict[str, Any]:
    redactor = SecretRedactor(config)
    method = str(environ.get("REQUEST_METHOD", ""))
    path = str(environ.get("PATH_INFO", ""))
    query_str = str(environ.get("QUERY_STRING", ""))

    if query_str:
        masked_url = redactor.redact_url(f"http://local{path}?{query_str}")
        query_str = masked_url.split("?", 1)[1] if "?" in masked_url else ""

    headers: dict[str, str] = {}
    for k, v in environ.items():
        if k.startswith("HTTP_"):
            header_name = k[5:].replace("_", "-").lower()
            val_str = str(v)
            if config.redact_secrets and redactor.is_secret_key(header_name):
                headers[header_name] = redactor.redact_key_value(header_name)
            else:
                headers[header_name] = redactor.redact_text(val_str[:120])

    req: dict[str, Any] = {
        "protocol": "wsgi",
        "method": method,
        "path": path,
        "query_string": query_str,
        "headers": headers,
    }
    remote = environ.get("REMOTE_ADDR")
    if remote and not config.redact_pii:
        req["client_host"] = str(remote)
    return req


class CrashCapsuleWSGIMiddleware:
    """WSGI middleware that captures a CrashCapsule on unhandled HTTP exceptions.

    Usage with Flask::

        app.wsgi_app = CrashCapsuleWSGIMiddleware(app.wsgi_app)
    """

    def __init__(
        self,
        app: WSGIApp,
        *,
        config: CapsuleConfig | None = None,
        save: bool = True,
    ) -> None:
        self.app = app
        self.config = config
        self.save = save
        self.last_capsule_id: str | None = None

    def __call__(
        self,
        environ: dict[str, Any],
        start_response: Callable[..., Any],
    ) -> Iterable[bytes]:
        try:
            return self.app(environ, start_response)
        except BaseException as exc:
            cfg = self.config if self.config is not None else get_active_config()
            req_ctx = _extract_wsgi_request(environ, cfg)
            capsule = safe_capture_exception(
                exc,
                config=cfg,
                tags={"source": "wsgi", "method": str(req_ctx.get("method", ""))},
                request_context=req_ctx,
            )
            if capsule is not None:
                self.last_capsule_id = capsule.capsule_id
                if self.save:
                    store = CapsuleStore(cfg.store_dir, max_stored=cfg.max_stored)
                    store.save(capsule)
            raise

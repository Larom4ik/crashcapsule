"""Tests for ASGI middleware, WSGI middleware, and pytest plugin integration."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

from crashcapsule.config import CapsuleConfig
from crashcapsule.integrations.asgi import CrashCapsuleASGIMiddleware
from crashcapsule.integrations.wsgi import CrashCapsuleWSGIMiddleware
from crashcapsule.storage import CapsuleStore

if TYPE_CHECKING:
    from pathlib import Path


def test_asgi_middleware_captures_redacted_http_request(tmp_path: Path) -> None:
    store_dir = tmp_path / ".crashcapsule"
    cfg = CapsuleConfig(store_dir=store_dir, print_hint=False)

    async def broken_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        _ = (scope, receive, send)
        order_total = -10
        raise ValueError(f"invalid order total: {order_total}")

    wrapped = CrashCapsuleASGIMiddleware(broken_app, config=cfg)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/checkout",
        "query_string": b"api_key=secret_query_val&currency=USD",
        "headers": [
            (b"authorization", b"Bearer super_secret_jwt_value_12345"),
            (b"user-agent", b"pytest-client/1.0"),
        ],
        "client": ("10.0.0.5", 50000),
    }

    async def dummy_recv() -> dict[str, Any]:
        return {}

    async def dummy_send(msg: dict[str, Any]) -> None:
        _ = msg

    with pytest.raises(ValueError, match="invalid order total"):
        asyncio.run(wrapped(scope, dummy_recv, dummy_send))

    assert wrapped.last_capsule_id is not None
    cap = CapsuleStore(store_dir).load(wrapped.last_capsule_id)
    assert cap is not None
    assert cap.request_context is not None
    assert cap.request_context["method"] == "POST"
    assert cap.request_context["path"] == "/v1/checkout"
    assert "secret_query_val" not in cap.request_context["query_string"]
    assert "currency=USD" in cap.request_context["query_string"]
    assert "super_secret_jwt_value_12345" not in str(cap.request_context["headers"])
    assert "[REDACTED" in cap.request_context["headers"]["authorization"]


def test_wsgi_middleware_captures_redacted_http_request(tmp_path: Path) -> None:
    store_dir = tmp_path / ".crashcapsule"
    cfg = CapsuleConfig(store_dir=store_dir, print_hint=False)

    def broken_wsgi(environ: dict[str, Any], start_response: Any) -> list[bytes]:
        _ = (environ, start_response)
        raise RuntimeError("wsgi db outage")

    wrapped = CrashCapsuleWSGIMiddleware(broken_wsgi, config=cfg)
    environ = {
        "REQUEST_METHOD": "GET",
        "PATH_INFO": "/items",
        "QUERY_STRING": "token=top_secret_999&page=2",
        "HTTP_COOKIE": "session=abc123secret",
        "HTTP_ACCEPT": "application/json",
        "REMOTE_ADDR": "127.0.0.1",
    }

    with pytest.raises(RuntimeError, match="wsgi db outage"):
        wrapped(environ, lambda status, headers: None)

    assert wrapped.last_capsule_id is not None
    cap = CapsuleStore(store_dir).load(wrapped.last_capsule_id)
    assert cap is not None
    assert cap.request_context is not None
    assert cap.request_context["path"] == "/items"
    assert "top_secret_999" not in cap.request_context["query_string"]
    assert "abc123secret" not in str(cap.request_context["headers"])


def test_pytest_plugin_captures_failing_test(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.parametrize("denom", [0])
        def test_div_fail(denom):
            api_key = "".join(["sk-proj-", "abcdefghijklmnopqrstuvwxyz1234567890"])
            numerator = 10
            assert numerator / denom == 1
        """
    )
    store_dir = pytester.path / ".caps"
    result = pytester.runpytest("--capsule", f"--capsule-dir={store_dir}")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*CrashCapsule Summary*", "*test_div_fail*"])

    store = CapsuleStore(store_dir)
    cap = store.load_latest()
    assert cap is not None
    assert cap.primary_exception.exc_type == "ZeroDivisionError"
    assert cap.test_context is not None
    assert "test_div_fail" in cap.test_context["nodeid"]
    assert cap.primary_frame is not None
    assert cap.primary_frame.locals["api_key"].redacted is True
    assert cap.primary_frame.locals["api_key"].summary == "[REDACTED:key=api_key]"

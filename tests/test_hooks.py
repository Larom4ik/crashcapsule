"""Tests for global hooks (sys/threading/asyncio), capture context manager, and @watch."""

from __future__ import annotations

import asyncio
import sys
import threading
from typing import TYPE_CHECKING

import pytest

import crashcapsule
from crashcapsule.storage import CapsuleStore

if TYPE_CHECKING:
    from pathlib import Path


def test_install_uninstall_sys_excepthook(tmp_path: Path) -> None:
    store_dir = tmp_path / ".crashcapsule"
    orig = sys.excepthook

    cfg = crashcapsule.install(store_dir=store_dir, print_hint=False)
    assert crashcapsule.is_installed() is True
    assert cfg.store_dir == store_dir

    # Simulate an uncaught exception hitting sys.excepthook
    captured_orig: list[str] = []

    try:
        raise KeyError("missing_feature_flag")
    except KeyError as exc:
        # Call installed excepthook while redirecting stderr cleanly
        # Temporarily swap _ORIG_SYS_EXCEPTHOOK indirectly by just invoking sys.excepthook
        # and checking the saved capsule
        assert exc.__traceback__ is not None
        sys.excepthook(type(exc), exc, exc.__traceback__)
        captured_orig.append("called")

    assert captured_orig == ["called"]
    store = CapsuleStore(store_dir)
    latest = store.load_latest()
    assert latest is not None
    assert latest.primary_exception.exc_type == "KeyError"

    crashcapsule.uninstall()
    assert crashcapsule.is_installed() is False
    assert sys.excepthook is orig


def test_capture_context_manager_reraise_and_suppress(tmp_path: Path) -> None:
    store_dir = tmp_path / ".crashcapsule"
    crashcapsule.install(store_dir=store_dir, print_hint=False)

    with (
        pytest.raises(ValueError, match="boom"),
        crashcapsule.capture(tags={"flow": "sync"}, reraise=True) as ctx,
    ):
        raise ValueError("boom")

    assert ctx.capsule is not None
    assert ctx.capsule.tags == {"flow": "sync"}

    # Suppressed mode (reraise=False)
    with crashcapsule.capture(reraise=False, save=False) as suppressed:
        raise IndexError("out of bounds")

    assert suppressed.capsule is not None
    assert suppressed.capsule.primary_exception.exc_type == "IndexError"


def test_watch_decorator_sync_and_async(tmp_path: Path) -> None:
    store_dir = tmp_path / ".crashcapsule"
    crashcapsule.install(store_dir=store_dir, print_hint=False)

    @crashcapsule.watch(tags={"fn": "sync_boom"})
    def sync_boom(x: int) -> int:
        return x // 0

    with pytest.raises(ZeroDivisionError):
        sync_boom(5)

    @crashcapsule.watch(tags={"fn": "async_boom"})
    async def async_boom(name: str) -> None:
        raise RuntimeError(f"failed for {name}")

    with pytest.raises(RuntimeError, match="failed for alice"):
        asyncio.run(async_boom("alice"))

    store = CapsuleStore(store_dir)
    entries = store.list_entries(limit=10)
    assert len(entries) == 2
    assert entries[0].exc_type == "RuntimeError"
    assert entries[1].exc_type == "ZeroDivisionError"


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_threading_excepthook_captures_thread_crash(tmp_path: Path) -> None:
    store_dir = tmp_path / ".crashcapsule"
    crashcapsule.install(store_dir=store_dir, print_hint=False, hook_threads=True)

    def _worker() -> None:
        raise ArithmeticError("thread math crash")

    t = threading.Thread(target=_worker)
    t.start()
    t.join(timeout=5)

    store = CapsuleStore(store_dir)
    latest = store.load_latest()
    assert latest is not None
    assert latest.primary_exception.exc_type == "ArithmeticError"


def test_asyncio_hook_captures_unhandled_task_exception(tmp_path: Path) -> None:
    store_dir = tmp_path / ".crashcapsule"
    cfg = crashcapsule.install(store_dir=store_dir, print_hint=False)

    async def _run() -> None:
        crashcapsule.install_asyncio_hook(config=cfg)
        loop = asyncio.get_running_loop()
        try:
            raise TimeoutError("upstream hung")
        except TimeoutError as exc:
            loop.call_exception_handler({"message": "task failed", "exception": exc})

    asyncio.run(_run())
    latest = CapsuleStore(store_dir).load_latest()
    assert latest is not None
    assert latest.primary_exception.exc_type == "TimeoutError"

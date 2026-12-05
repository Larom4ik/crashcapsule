"""Global exception hooks, context manager, and sync/async decorator API."""

from __future__ import annotations

import asyncio
import functools
import inspect
import sys
import threading
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, overload

from crashcapsule.capture import safe_capture_exception
from crashcapsule.config import CapsuleConfig
from crashcapsule.storage import CapsuleStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType

    from crashcapsule.models import CrashCapsule

P = ParamSpec("P")
R = TypeVar("R")

_HOOK_LOCK = threading.RLock()
_INSTALLED = False
_ACTIVE_CONFIG: CapsuleConfig | None = None
_ORIG_SYS_EXCEPTHOOK: (
    Callable[[type[BaseException], BaseException, TracebackType | None], Any] | None
) = None
_ORIG_THREADING_EXCEPTHOOK: Callable[[threading.ExceptHookArgs], Any] | None = None

_IGNORED_DEFAULT_EXCS: tuple[type[BaseException], ...] = (KeyboardInterrupt, SystemExit)


def _persist_and_hint(capsule: CrashCapsule, config: CapsuleConfig) -> None:
    try:
        store = CapsuleStore(config.store_dir, max_stored=config.max_stored)
        store.save(capsule)
        if config.print_hint:
            sys.stderr.write(
                f"\n[crashcapsule] Saved {capsule.capsule_id} "
                f"(~{capsule.token_estimate} tokens, redacted={capsule.redaction.total}). "
                f"Inspect via `crashcapsule show {capsule.capsule_id}` or MCP `crash://latest`.\n"
            )
    except Exception:
        pass


def _handle_uncaught(exc: BaseException, config: CapsuleConfig) -> CrashCapsule | None:
    if isinstance(exc, _IGNORED_DEFAULT_EXCS):
        return None
    capsule = safe_capture_exception(exc, config=config)
    if capsule is not None:
        _persist_and_hint(capsule, config)
    return capsule


def install(
    *,
    config: CapsuleConfig | None = None,
    max_tokens: int | None = None,
    store_dir: Path | str | None = None,
    max_stored: int | None = None,
    redact_secrets: bool | None = None,
    redact_env_secrets: bool | None = None,
    redact_pii: bool | None = None,
    print_hint: bool | None = None,
    project_root: Path | str | None = None,
    hook_threads: bool = True,
) -> CapsuleConfig:
    """Install global ``sys.excepthook`` (and optional ``threading.excepthook``).

    Returns the active ``CapsuleConfig``. Calling ``install()`` again updates
    the configuration cleanly without stacking duplicate wrappers.
    """
    global _INSTALLED, _ACTIVE_CONFIG, _ORIG_SYS_EXCEPTHOOK, _ORIG_THREADING_EXCEPTHOOK

    cfg = config if config is not None else CapsuleConfig.from_env()
    if max_tokens is not None:
        cfg.max_tokens = max_tokens
    if store_dir is not None:
        cfg.store_dir = Path(store_dir)
    if max_stored is not None:
        cfg.max_stored = max_stored
    if redact_secrets is not None:
        cfg.redact_secrets = redact_secrets
    if redact_env_secrets is not None:
        cfg.redact_env_secrets = redact_env_secrets
    if redact_pii is not None:
        cfg.redact_pii = redact_pii
    if print_hint is not None:
        cfg.print_hint = print_hint
    if project_root is not None:
        cfg.project_root = Path(project_root)

    with _HOOK_LOCK:
        _ACTIVE_CONFIG = cfg
        if not _INSTALLED:
            _ORIG_SYS_EXCEPTHOOK = sys.excepthook

            def _sys_hook(
                exc_type: type[BaseException],
                exc_value: BaseException,
                exc_tb: TracebackType | None,
            ) -> None:
                active = _ACTIVE_CONFIG
                if active is not None:
                    _handle_uncaught(exc_value, active)
                if _ORIG_SYS_EXCEPTHOOK is not None:
                    _ORIG_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)

            sys.excepthook = _sys_hook

            if hook_threads:
                _ORIG_THREADING_EXCEPTHOOK = threading.excepthook

                def _thread_hook(args: threading.ExceptHookArgs) -> None:
                    active = _ACTIVE_CONFIG
                    if active is not None and args.exc_value is not None:
                        _handle_uncaught(args.exc_value, active)
                    if _ORIG_THREADING_EXCEPTHOOK is not None:
                        _ORIG_THREADING_EXCEPTHOOK(args)

                threading.excepthook = _thread_hook

            _INSTALLED = True

    return cfg


def uninstall() -> None:
    """Restore original ``sys.excepthook`` and ``threading.excepthook``."""
    global _INSTALLED, _ACTIVE_CONFIG, _ORIG_SYS_EXCEPTHOOK, _ORIG_THREADING_EXCEPTHOOK

    with _HOOK_LOCK:
        if not _INSTALLED:
            return
        if _ORIG_SYS_EXCEPTHOOK is not None:
            sys.excepthook = _ORIG_SYS_EXCEPTHOOK
        if _ORIG_THREADING_EXCEPTHOOK is not None:
            threading.excepthook = _ORIG_THREADING_EXCEPTHOOK
        _ORIG_SYS_EXCEPTHOOK = None
        _ORIG_THREADING_EXCEPTHOOK = None
        _ACTIVE_CONFIG = None
        _INSTALLED = False


def is_installed() -> bool:
    """Return True if global CrashCapsule hooks are currently installed."""
    return _INSTALLED


def get_active_config() -> CapsuleConfig:
    """Return the active installed configuration, or load defaults from environment."""
    return _ACTIVE_CONFIG if _ACTIVE_CONFIG is not None else CapsuleConfig.from_env()


def install_asyncio_hook(
    loop: asyncio.AbstractEventLoop | None = None,
    *,
    config: CapsuleConfig | None = None,
) -> None:
    """Attach CrashCapsule capture to an ``asyncio`` event loop exception handler."""
    target_loop = loop if loop is not None else asyncio.get_running_loop()
    orig_handler = target_loop.get_exception_handler()
    cfg = config if config is not None else get_active_config()

    def _async_handler(
        current_loop: asyncio.AbstractEventLoop,
        context: dict[str, Any],
    ) -> None:
        exc = context.get("exception")
        if isinstance(exc, BaseException):
            _handle_uncaught(exc, cfg)
        if orig_handler is not None:
            orig_handler(current_loop, context)
        else:
            current_loop.default_exception_handler(context)

    target_loop.set_exception_handler(_async_handler)


class capture(AbstractContextManager["capture"]):
    """Context manager that captures a CrashCapsule if an exception occurs inside the block.

    Example::

        with crashcapsule.capture(tags={"step": "ingest"}) as cap:
            risky_operation()
    """

    def __init__(
        self,
        *,
        config: CapsuleConfig | None = None,
        tags: dict[str, str] | None = None,
        extra: dict[str, Any] | None = None,
        save: bool = True,
        reraise: bool = True,
        max_tokens: int | None = None,
    ) -> None:
        self.config = config
        self.tags = tags
        self.extra = extra
        self.save = save
        self.reraise = reraise
        self.max_tokens = max_tokens
        self.capsule: CrashCapsule | None = None

    def __enter__(self) -> capture:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        if exc_val is None or isinstance(exc_val, _IGNORED_DEFAULT_EXCS):
            return False
        cfg = self.config if self.config is not None else get_active_config()
        cap = safe_capture_exception(
            exc_val,
            config=cfg,
            tags=self.tags,
            extra=self.extra,
            max_tokens=self.max_tokens,
        )
        self.capsule = cap
        if cap is not None and self.save:
            _persist_and_hint(cap, cfg)
        return not self.reraise


@overload
def watch(func: Callable[P, R]) -> Callable[P, R]: ...


@overload
def watch(
    *,
    config: CapsuleConfig | None = None,
    tags: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
    save: bool = True,
    max_tokens: int | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def watch(
    func: Callable[P, R] | None = None,
    *,
    config: CapsuleConfig | None = None,
    tags: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
    save: bool = True,
    max_tokens: int | None = None,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator capturing a CrashCapsule whenever a sync or async function raises."""

    def _decorate(fn: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def _async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                try:
                    return await fn(*args, **kwargs)
                except BaseException as exc:
                    if not isinstance(exc, _IGNORED_DEFAULT_EXCS):
                        cfg = config if config is not None else get_active_config()
                        cap = safe_capture_exception(
                            exc,
                            config=cfg,
                            tags=tags,
                            extra=extra,
                            max_tokens=max_tokens,
                        )
                        if cap is not None and save:
                            _persist_and_hint(cap, cfg)
                    raise

            return _async_wrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def _sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return fn(*args, **kwargs)
            except BaseException as exc:
                if not isinstance(exc, _IGNORED_DEFAULT_EXCS):
                    cfg = config if config is not None else get_active_config()
                    cap = safe_capture_exception(
                        exc,
                        config=cfg,
                        tags=tags,
                        extra=extra,
                        max_tokens=max_tokens,
                    )
                    if cap is not None and save:
                        _persist_and_hint(cap, cfg)
                raise

        return _sync_wrapper

    if func is not None:
        return _decorate(func)
    return _decorate

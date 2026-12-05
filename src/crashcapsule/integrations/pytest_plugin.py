"""Pytest plugin (``pytest11`` entry point) for automatic CrashCapsule capture on test failures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from crashcapsule.capture import safe_capture_exception
from crashcapsule.config import CapsuleConfig
from crashcapsule.storage import CapsuleStore

_CAPTURED_KEY = "_crashcapsule_saved_ids"


def pytest_addoption(parser: Any) -> None:
    group = parser.getgroup("crashcapsule", "LLM-native crash capsules for failed tests")
    group.addoption(
        "--capsule",
        action="store_true",
        default=False,
        help="Capture a redacted, token-budgeted CrashCapsule on every test failure.",
    )
    group.addoption(
        "--capsule-dir",
        action="store",
        default=None,
        help="Directory to store CrashCapsules (default: .crashcapsule).",
    )
    group.addoption(
        "--capsule-budget",
        action="store",
        type=int,
        default=None,
        help="Maximum token budget per captured CrashCapsule (default: 1800).",
    )
    group.addoption(
        "--capsule-redact-pii",
        action="store_true",
        default=False,
        help="Also redact emails, IPs, and credit card numbers in captured capsules.",
    )


def pytest_configure(config: Any) -> None:
    setattr(config, _CAPTURED_KEY, [])


def pytest_exception_interact(node: Any, call: Any, report: Any) -> None:
    """Capture live exception locals while the traceback frames are still alive."""
    if not node.config.getoption("--capsule", default=False):
        return
    if call.excinfo is None:
        return
    exc = call.excinfo.value
    if not isinstance(exc, BaseException):
        return

    cfg = CapsuleConfig.from_env()
    custom_dir = node.config.getoption("--capsule-dir", default=None)
    custom_budget = node.config.getoption("--capsule-budget", default=None)
    redact_pii = node.config.getoption("--capsule-redact-pii", default=False)

    if custom_dir:
        cfg.store_dir = Path(custom_dir)
    if custom_budget:
        cfg.max_tokens = int(custom_budget)
    if redact_pii:
        cfg.redact_pii = True
    cfg.print_hint = False

    test_ctx: dict[str, Any] = {
        "nodeid": str(getattr(node, "nodeid", "")),
        "phase": str(getattr(call, "when", "call")),
    }
    callspec = getattr(node, "callspec", None)
    if callspec is not None and hasattr(callspec, "params"):
        test_ctx["params"] = dict(callspec.params)

    capsule = safe_capture_exception(
        exc,
        config=cfg,
        tags={"source": "pytest", "phase": test_ctx["phase"]},
        test_context=test_ctx,
    )
    if capsule is None:
        return

    store = CapsuleStore(cfg.store_dir, max_stored=cfg.max_stored)
    store.save(capsule)

    saved: list[tuple[str, str]] = getattr(node.config, _CAPTURED_KEY, [])
    saved.append((test_ctx["nodeid"], capsule.capsule_id))
    setattr(node.config, _CAPTURED_KEY, saved)

    if hasattr(report, "sections"):
        report.sections.append(
            (
                "CrashCapsule",
                f"Saved {capsule.capsule_id} (~{capsule.token_estimate} tokens, "
                f"redacted={capsule.redaction.total}) -> `crashcapsule show {capsule.capsule_id}`",
            )
        )


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: Any) -> None:
    _ = exitstatus
    saved: list[tuple[str, str]] = getattr(config, _CAPTURED_KEY, [])
    if not saved:
        return
    terminalreporter.write_sep("=", "CrashCapsule Summary")
    for nodeid, cap_id in saved:
        terminalreporter.write_line(f"  {cap_id}  <-  {nodeid}")
    terminalreporter.write_line(
        "  Run `crashcapsule show latest` or point your MCP agent to `crash://latest`."
    )

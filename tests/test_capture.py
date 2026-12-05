"""Tests for core exception capture, AST focusing, exception chains, and serialization."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

import crashcapsule
from crashcapsule.config import CapsuleConfig
from crashcapsule.models import CrashCapsule

if TYPE_CHECKING:
    from pathlib import Path


def test_capture_exception_focuses_failing_line_and_redacts_secrets() -> None:
    class Worker:
        def __init__(self) -> None:
            self.divisor = 0
            self.api_key = "".join(["sk-proj-", "abcdefghijklmnopqrstuvwxyz1234567890"])

        def compute(self, numerator: int) -> float:
            unrelated = "just noise"
            _ = unrelated
            return numerator / self.divisor

    worker = Worker()
    try:
        worker.compute(42)
    except ZeroDivisionError as exc:
        cap = crashcapsule.capture_exception(exc, tags={"env": "test"}, extra={"run": 1})

    assert cap.primary_exception.exc_type == "ZeroDivisionError"
    pframe = cap.primary_frame
    assert pframe is not None
    assert pframe.function == "compute"
    assert "numerator" in pframe.focused_vars
    assert "self.divisor" in pframe.focused_vars
    assert pframe.locals["numerator"].focused is True
    assert pframe.locals["self.divisor"].summary == "0"

    md = cap.to_markdown()
    assert "★ `numerator`" in md
    assert "★ `self.divisor`" in md
    assert "abcdefghijklmnopqrstuvwxyz1234567890" not in md

    # JSON round-trip integrity
    restored = CrashCapsule.from_json(cap.to_json())
    assert restored.capsule_id == cap.capsule_id
    assert restored.primary_exception.exc_type == "ZeroDivisionError"
    assert restored.tags == {"env": "test"}


def test_capture_chained_exceptions_and_notes() -> None:
    fake_tok = "".join(["sk-proj-", "abcdefghijklmnopqrstuvwxyz1234567890"])
    try:
        try:
            raise ValueError(f"bad input token {fake_tok}")
        except ValueError as inner:
            err = RuntimeError("pipeline step failed")
            if hasattr(err, "add_note"):
                err.add_note("retry #3 aborted")
            raise err from inner
    except RuntimeError as outer:
        cap = crashcapsule.capture_exception(outer)

    types = [n.exc_type for n in cap.exception_chain]
    relations = [n.relation for n in cap.exception_chain]
    assert types == ["RuntimeError", "ValueError"]
    assert relations == ["primary", "cause"]
    assert "sk-proj-" not in cap.to_json()
    if sys.version_info >= (3, 11):
        assert "retry #3 aborted" in cap.exception_chain[0].notes


@pytest.mark.skipif(sys.version_info < (3, 11), reason="ExceptionGroup added in Python 3.11")
def test_capture_exception_group() -> None:
    import builtins

    exc_group_cls = builtins.ExceptionGroup
    try:
        raise exc_group_cls("batch failures", [KeyError("missing_id"), TypeError("bad type")])
    except BaseException as eg:
        cap = crashcapsule.capture_exception(eg)

    types = [n.exc_type for n in cap.exception_chain]
    assert "ExceptionGroup" in types
    assert "KeyError" in types
    assert "TypeError" in types


def test_capture_pydantic_validation_error_and_oserror_and_git_info(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real git metadata reading without subprocess
    git_dir = tmp_path / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/feat/capsule\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "feat").mkdir(parents=True, exist_ok=True)
    (git_dir / "refs" / "heads" / "feat" / "capsule").write_text(
        "abcdef1234567890abcdef1234567890\n", encoding="utf-8"
    )

    cfg = CapsuleConfig(project_root=tmp_path)
    try:
        raise FileNotFoundError(2, "No such file", "/tmp/missing_secret_file.txt")
    except OSError as exc:
        cap = crashcapsule.capture_exception(exc, config=cfg)

    assert cap.environment.git_branch == "feat/capsule"
    assert cap.environment.git_sha == "abcdef12"
    assert cap.primary_exception.details.get("errno") == 2

    # Real Pydantic ValidationError capture
    pydantic = pytest.importorskip("pydantic")

    class _User(pydantic.BaseModel):
        age: int
        api_key: str

    try:
        _User(age="not-an-int", api_key="secret_val_999")  # type: ignore[arg-type]
    except Exception as exc:
        p_cap = crashcapsule.capture_exception(exc, config=cfg)

    assert p_cap.primary_exception.exc_type == "ValidationError"
    assert "validation_errors" in p_cap.primary_exception.details

    # Config.from_env overrides
    monkeypatch.setenv("CRASHCAPSULE_MAX_TOKENS", "1234")
    monkeypatch.setenv("CRASHCAPSULE_REDACT_PII", "true")
    monkeypatch.setenv("CRASHCAPSULE_SECRET_KEYS", "pin_code,vault_id")
    env_cfg = CapsuleConfig.from_env()
    assert env_cfg.max_tokens == 1234
    assert env_cfg.redact_pii is True
    assert env_cfg.extra_secret_keys == ("pin_code", "vault_id")


def test_capture_without_active_exception_raises() -> None:
    with pytest.raises(RuntimeError, match="No active exception"):
        crashcapsule.capture_exception()


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        CapsuleConfig(max_tokens=50)
    with pytest.raises(ValueError, match="max_stored"):
        CapsuleConfig(max_stored=0)

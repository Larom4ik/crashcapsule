"""Core exception capture engine with stack classification, AST focus, and zero-crash safety."""

from __future__ import annotations

import datetime
import linecache
import os
import platform
import secrets
import sys
import sysconfig
from pathlib import Path
from typing import TYPE_CHECKING, Any

from crashcapsule.ast_focus import analyze_failing_line
from crashcapsule.budget import apply_token_budget
from crashcapsule.config import CapsuleConfig
from crashcapsule.models import (
    CodeLine,
    CrashCapsule,
    EnvironmentInfo,
    ExceptionNode,
    FrameSnapshot,
    VarSummary,
)
from crashcapsule.redaction import SecretRedactor
from crashcapsule.summarizers import SummarizeContext, has_mro_match, summarize_variable

if TYPE_CHECKING:
    from types import FrameType, TracebackType

_PACKAGE_DIR = str(Path(__file__).resolve().parent)
_STDLIB_DIRS: tuple[str, ...] = tuple(
    str(Path(p).resolve())
    for p in {
        sysconfig.get_path("stdlib") or "",
        sysconfig.get_path("platstdlib") or "",
    }
    if p
)


def _generate_capsule_id() -> str:
    now = datetime.datetime.now(datetime.timezone.utc)
    suffix = secrets.token_hex(2)
    return f"cc_{now.strftime('%Y%m%d_%H%M%S')}_{suffix}"


def _read_git_info(project_root: Path) -> tuple[str | None, str | None]:
    """Read git branch and short SHA directly from ``.git`` without spawning subprocesses."""
    try:
        current = project_root
        git_dir: Path | None = None
        for _ in range(6):
            candidate = current / ".git"
            if candidate.is_dir():
                git_dir = candidate
                break
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8", errors="ignore").strip()
                if text.startswith("gitdir:"):
                    rel = text.split(":", 1)[1].strip()
                    resolved = (current / rel).resolve()
                    if resolved.is_dir():
                        git_dir = resolved
                        break
            if current.parent == current:
                break
            current = current.parent

        if git_dir is None:
            return None, None

        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            return None, None
        head_text = head_file.read_text(encoding="utf-8", errors="ignore").strip()
        if head_text.startswith("ref:"):
            ref_path = head_text.split(":", 1)[1].strip()
            branch = ref_path.removeprefix("refs/heads/")
            ref_file = git_dir / ref_path
            sha: str | None = None
            if ref_file.is_file():
                sha = ref_file.read_text(encoding="utf-8", errors="ignore").strip()[:8]
            else:
                packed = git_dir / "packed-refs"
                if packed.is_file():
                    for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if line.endswith(f" {ref_path}"):
                            sha = line.split(" ", 1)[0][:8]
                            break
            return branch, sha
        return "detached", head_text[:8] if head_text else None
    except Exception:
        return None, None


def _collect_environment(config: CapsuleConfig) -> EnvironmentInfo:
    root = config.resolved_project_root()
    branch, sha = _read_git_info(root) if config.include_git_info else (None, None)
    return EnvironmentInfo(
        python_version=platform.python_version(),
        platform=f"{platform.system()} {platform.release()}".strip(),
        cwd=root.name or str(root),
        executable_name=Path(sys.executable).name if sys.executable else "python",
        git_branch=branch,
        git_sha=sha,
    )


def _is_internal_frame(filename: str) -> bool:
    if not filename or filename.startswith("<"):
        return False
    try:
        resolved = str(Path(filename).resolve())
        return resolved.startswith(_PACKAGE_DIR)
    except Exception:
        return False


def _classify_frame(filename: str, project_root: Path) -> tuple[bool, str]:
    """Classify whether a frame belongs to user code and format its display path."""
    if not filename or filename.startswith("<"):
        return False, filename or "<unknown>"
    try:
        path = Path(filename).resolve()
        path_str = str(path)
    except Exception:
        return False, filename

    lower_str = path_str.lower()
    if "site-packages" in lower_str or "dist-packages" in lower_str:
        # Shorten site-packages path to package-relative form for LLM clarity
        for marker in ("site-packages", "dist-packages"):
            idx = lower_str.find(marker)
            if idx != -1:
                rel = path_str[idx + len(marker) + 1 :].replace("\\", "/")
                return False, f"<pkg>/{rel}"
        return False, path.name

    for std_dir in _STDLIB_DIRS:
        if path_str.startswith(std_dir):
            rel = path_str[len(std_dir) :].lstrip("/\\").replace("\\", "/")
            return False, f"<stdlib>/{rel}"

    try:
        rel_path = path.relative_to(project_root)
        return True, rel_path.as_posix()
    except ValueError:
        # Outside workspace and not stdlib/site-packages (e.g. temp script or sibling repo)
        return True, path.as_posix()


def _extract_code_context(
    filename: str,
    lineno: int,
    context_lines: int,
    redactor: SecretRedactor,
) -> tuple[list[CodeLine], str]:
    if not filename or filename.startswith("<") or lineno <= 0:
        return [], ""
    try:
        all_lines = linecache.getlines(filename)
    except Exception:
        return [], ""
    if not all_lines or lineno > len(all_lines):
        return [], ""

    half = context_lines // 2
    start = max(1, lineno - half)
    end = min(len(all_lines), start + context_lines - 1)
    start = max(1, end - context_lines + 1)

    result: list[CodeLine] = []
    failing_line = ""
    for ln in range(start, end + 1):
        raw = all_lines[ln - 1].rstrip("\r\n")
        cleaned = redactor.redact_text(raw)
        is_err = ln == lineno
        if is_err:
            failing_line = raw
        result.append(CodeLine(lineno=ln, text=cleaned, is_error_line=is_err))
    return result, failing_line


def _extract_exception_details(exc: BaseException, redactor: SecretRedactor) -> dict[str, Any]:
    details: dict[str, Any] = {}
    # Pydantic ValidationError structured summary
    if has_mro_match(exc, "pydantic", frozenset({"ValidationError"})) or has_mro_match(
        exc, "pydantic_core", frozenset({"ValidationError"})
    ):
        try:
            errors_fn = getattr(exc, "errors", None)
            raw_errs: list[dict[str, Any]] = errors_fn() if callable(errors_fn) else []
            compact = []
            for err in raw_errs[:6]:
                loc = ".".join(str(p) for p in err.get("loc", ()))
                compact.append(f"{loc}: {redactor.redact_text(str(err.get('msg', '')))}")
            details["validation_errors"] = compact
        except Exception:
            details.setdefault("validation_errors", [])

    # SQLAlchemy / DBAPI statement & params
    stmt = getattr(exc, "statement", None)
    if isinstance(stmt, str) and stmt:
        details["sql_statement"] = redactor.redact_text(stmt[:300])
    params = getattr(exc, "params", None)
    if params is not None:
        details["sql_params"] = redactor.redact_text(repr(params)[:200])

    # OSError metadata
    if isinstance(exc, OSError):
        if exc.errno is not None:
            details["errno"] = exc.errno
        if exc.filename:
            details["filename"] = redactor.redact_text(str(exc.filename))

    return details


def _build_exception_chain(exc: BaseException, redactor: SecretRedactor) -> list[ExceptionNode]:
    chain: list[ExceptionNode] = []
    visited: set[int] = set()

    def _visit(current: BaseException, relation: str, depth: int = 0) -> None:
        if id(current) in visited or depth > 12:
            return
        visited.add(id(current))

        cls = type(current)
        notes_raw = getattr(current, "__notes__", ())
        notes = [redactor.redact_text(str(n)) for n in notes_raw] if notes_raw else []
        message = redactor.redact_text(str(current))
        details = _extract_exception_details(current, redactor)

        chain.append(
            ExceptionNode(
                exc_type=cls.__name__,
                module=cls.__module__,
                message=message,
                relation=relation,
                notes=notes,
                details=details,
            )
        )

        # Python 3.11+ ExceptionGroup / BaseExceptionGroup sub-exceptions
        sub_excs = getattr(current, "exceptions", None)
        if isinstance(sub_excs, tuple):
            for sub in sub_excs[:5]:
                if isinstance(sub, BaseException):
                    _visit(sub, "sub_exception", depth + 1)

        if current.__cause__ is not None:
            _visit(current.__cause__, "cause", depth + 1)
        elif current.__context__ is not None and not current.__suppress_context__:
            _visit(current.__context__, "context", depth + 1)

    _visit(exc, "primary")
    return chain


def _resolve_dotted_attr(f_locals: dict[str, Any], dotted: str) -> tuple[bool, Any]:
    parts = dotted.split(".")
    if not parts or parts[0] not in f_locals:
        return False, None
    cur = f_locals[parts[0]]
    for attr in parts[1:]:
        try:
            # Prefer safe __dict__ lookup to avoid property side effects when possible
            raw_dict = object.__getattribute__(cur, "__dict__")
            if isinstance(raw_dict, dict) and attr in raw_dict:
                cur = raw_dict[attr]
                continue
        except Exception:
            pass
        try:
            # Check class descriptors: skip properties to avoid side effects
            cls_attr = getattr(type(cur), attr, None)
            if isinstance(cls_attr, property):
                return False, None
            cur = getattr(cur, attr)
        except Exception:
            return False, None
    return True, cur


def _is_noisy_local(name: str, value: Any) -> bool:
    """Filter out module/function imports and internal dunders unless explicitly focused."""
    if name.startswith("__") and name.endswith("__"):
        return True
    cls_name = type(value).__name__
    return cls_name in {"module", "function", "builtin_function_or_method", "type"}


def _capture_frame_locals(
    frame: FrameType,
    failing_line: str,
    config: CapsuleConfig,
    redactor: SecretRedactor,
    is_user_code: bool,
) -> tuple[list[str], dict[str, VarSummary]]:
    if not is_user_code and not config.include_library_locals:
        return [], {}

    try:
        raw_locals = dict(frame.f_locals)
    except Exception:
        return [], {}

    focus = analyze_failing_line(failing_line)
    ctx = SummarizeContext(config=config, redactor=redactor)
    captured: dict[str, VarSummary] = {}
    focused_captured: list[str] = []

    # 1. Capture focused dotted attributes first (e.g. self.retries, cfg.timeout)
    for dotted in focus.dotted_attrs:
        if len(captured) >= config.max_vars_per_frame:
            break
        found, val = _resolve_dotted_attr(raw_locals, dotted)
        if found and not callable(val):
            captured[dotted] = summarize_variable(dotted, val, ctx, focused=True)
            focused_captured.append(dotted)

    # 2. Capture focused plain variable names from the failing line
    for name in focus.names:
        if len(captured) >= config.max_vars_per_frame:
            break
        if name in raw_locals and name not in captured:
            val = raw_locals[name]
            # Skip bare `self` if we already captured specific `self.<attr>` fields,
            # unless `self` is the only reference.
            if name == "self" and any(d.startswith("self.") for d in focused_captured):
                continue
            if type(val).__name__ in {"module", "function", "builtin_function_or_method"}:
                continue
            captured[name] = summarize_variable(name, val, ctx, focused=True)
            focused_captured.append(name)

    # 3. Fill remaining budget with non-noisy local variables
    for name, val in raw_locals.items():
        if len(captured) >= config.max_vars_per_frame:
            break
        if name in captured or _is_noisy_local(name, val):
            continue
        captured[name] = summarize_variable(name, val, ctx, focused=False)

    return focused_captured, captured


def _collect_raw_tb_frames(tb: TracebackType | None) -> list[tuple[FrameType, int]]:
    frames: list[tuple[FrameType, int]] = []
    cur = tb
    while cur is not None:
        frames.append((cur.tb_frame, cur.tb_lineno))
        cur = cur.tb_next
    return frames


def capture_exception(
    exc: BaseException | None = None,
    *,
    config: CapsuleConfig | None = None,
    tags: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
    request_context: dict[str, Any] | None = None,
    test_context: dict[str, Any] | None = None,
    max_tokens: int | None = None,
) -> CrashCapsule:
    """Capture a complete, secret-redacted, token-budgeted ``CrashCapsule``.

    If ``exc`` is ``None``, captures the currently active exception from ``sys.exc_info()``.
    """
    cfg = config if config is not None else CapsuleConfig.from_env()
    effective_budget = max_tokens if max_tokens is not None else cfg.max_tokens
    redactor = SecretRedactor(cfg)
    project_root = cfg.resolved_project_root()

    if exc is None:
        active = sys.exc_info()[1]
        if active is None:
            raise RuntimeError("No active exception to capture; pass `exc` explicitly.")
        exc = active

    exc_chain = _build_exception_chain(exc, redactor)
    raw_frames = _collect_raw_tb_frames(exc.__traceback__)

    # Filter out CrashCapsule internal frames
    filtered_frames = [
        (fr, ln) for fr, ln in raw_frames if not _is_internal_frame(fr.f_code.co_filename)
    ]
    if not filtered_frames:
        filtered_frames = raw_frames

    # Keep up to max_frames (favoring innermost frames)
    overflow = 0
    if len(filtered_frames) > cfg.max_frames:
        overflow = len(filtered_frames) - cfg.max_frames
        filtered_frames = filtered_frames[-cfg.max_frames :]

    snapshots: list[FrameSnapshot] = []
    collapsed_pending = overflow
    total_collapsed = overflow
    last_idx = len(filtered_frames) - 1

    for pos, (frame, lineno) in enumerate(filtered_frames):
        filename = frame.f_code.co_filename
        is_user, display_name = _classify_frame(filename, project_root)
        is_innermost = pos == last_idx

        # Collapse intermediate library frames, but always retain user frames and the crash site
        if not is_user and not is_innermost:
            collapsed_pending += 1
            total_collapsed += 1
            continue

        code_ctx, failing_line = _extract_code_context(
            filename, lineno, cfg.context_lines, redactor
        )
        # Always inspect locals on the crash site if no user frames exist
        inspect_locals = is_user or (is_innermost and not any(s.is_user_code for s in snapshots))
        focused_vars, frame_locals = _capture_frame_locals(
            frame,
            failing_line,
            cfg,
            redactor,
            is_user_code=inspect_locals,
        )

        snapshots.append(
            FrameSnapshot(
                index=len(snapshots),
                filename=display_name,
                lineno=lineno,
                function=frame.f_code.co_name,
                is_user_code=is_user,
                code_context=code_ctx,
                focused_vars=focused_vars,
                locals=frame_locals,
                collapsed_before=collapsed_pending,
            )
        )
        collapsed_pending = 0

    sanitized_extra = redactor.redact_mapping(dict(extra)) if extra else {}
    sanitized_req = redactor.redact_mapping(dict(request_context)) if request_context else None
    sanitized_test = redactor.redact_mapping(dict(test_context)) if test_context else None
    sanitized_tags = {str(k): redactor.redact_text(str(v)) for k, v in (tags or {}).items()}

    capsule = CrashCapsule(
        capsule_id=_generate_capsule_id(),
        created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        environment=_collect_environment(cfg),
        exception_chain=exc_chain,
        frames=snapshots,
        collapsed_library_frames=total_collapsed,
        request_context=sanitized_req,
        test_context=sanitized_test,
        tags=sanitized_tags,
        extra=sanitized_extra,
        redaction=redactor.report,
        max_tokens=effective_budget,
    )

    return apply_token_budget(capsule, effective_budget, in_place=True)


def safe_capture_exception(
    exc: BaseException,
    **kwargs: Any,
) -> CrashCapsule | None:
    """Fault-isolated wrapper around ``capture_exception`` that never raises."""
    try:
        return capture_exception(exc, **kwargs)
    except Exception:
        # Absolute zero-crash guarantee for hooks & middleware
        if os.environ.get("CRASHCAPSULE_DEBUG") == "1":
            raise
        return None

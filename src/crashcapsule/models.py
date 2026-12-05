"""Strictly typed data models representing a captured CrashCapsule."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"


@dataclass(slots=True)
class VarSummary:
    """Compact, secret-redacted representation of a runtime variable."""

    name: str
    type_name: str
    summary: str
    focused: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    redacted: bool = False
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "type": self.type_name,
            "summary": self.summary,
        }
        if self.focused:
            data["focused"] = True
        if self.details:
            data["details"] = self.details
        if self.redacted:
            data["redacted"] = True
        if self.truncated:
            data["truncated"] = True
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VarSummary:
        return cls(
            name=str(data.get("name", "")),
            type_name=str(data.get("type", "unknown")),
            summary=str(data.get("summary", "")),
            focused=bool(data.get("focused", False)),
            details=dict(data.get("details", {})),
            redacted=bool(data.get("redacted", False)),
            truncated=bool(data.get("truncated", False)),
        )


@dataclass(slots=True)
class CodeLine:
    """A single source line in a frame's code snippet."""

    lineno: int
    text: str
    is_error_line: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "lineno": self.lineno,
            "text": self.text,
            "is_error_line": self.is_error_line,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CodeLine:
        return cls(
            lineno=int(data.get("lineno", 0)),
            text=str(data.get("text", "")),
            is_error_line=bool(data.get("is_error_line", False)),
        )


@dataclass(slots=True)
class FrameSnapshot:
    """Captured diagnostics for a single stack frame."""

    index: int
    filename: str
    lineno: int
    function: str
    is_user_code: bool
    code_context: list[CodeLine] = field(default_factory=list)
    focused_vars: list[str] = field(default_factory=list)
    locals: dict[str, VarSummary] = field(default_factory=dict)
    collapsed_before: int = 0

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "index": self.index,
            "filename": self.filename,
            "lineno": self.lineno,
            "function": self.function,
            "is_user_code": self.is_user_code,
            "code_context": [line.to_dict() for line in self.code_context],
            "focused_vars": list(self.focused_vars),
            "locals": {k: v.to_dict() for k, v in self.locals.items()},
        }
        if self.collapsed_before > 0:
            data["collapsed_before"] = self.collapsed_before
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrameSnapshot:
        raw_locals = data.get("locals", {})
        parsed_locals: dict[str, VarSummary] = {}
        if isinstance(raw_locals, dict):
            for key, value in raw_locals.items():
                if isinstance(value, dict):
                    parsed_locals[str(key)] = VarSummary.from_dict(value)
        raw_code = data.get("code_context", [])
        code_lines = [CodeLine.from_dict(item) for item in raw_code if isinstance(item, dict)]
        return cls(
            index=int(data.get("index", 0)),
            filename=str(data.get("filename", "<unknown>")),
            lineno=int(data.get("lineno", 0)),
            function=str(data.get("function", "<module>")),
            is_user_code=bool(data.get("is_user_code", False)),
            code_context=code_lines,
            focused_vars=[str(v) for v in data.get("focused_vars", [])],
            locals=parsed_locals,
            collapsed_before=int(data.get("collapsed_before", 0)),
        )


@dataclass(slots=True)
class ExceptionNode:
    """An exception in the causal chain (supports ``__cause__``, ``__context__``, and groups)."""

    exc_type: str
    module: str
    message: str
    relation: str = "primary"  # "primary" | "cause" | "context" | "sub_exception"
    notes: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "type": self.exc_type,
            "module": self.module,
            "message": self.message,
            "relation": self.relation,
        }
        if self.notes:
            data["notes"] = list(self.notes)
        if self.details:
            data["details"] = self.details
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExceptionNode:
        return cls(
            exc_type=str(data.get("type", "Exception")),
            module=str(data.get("module", "builtins")),
            message=str(data.get("message", "")),
            relation=str(data.get("relation", "primary")),
            notes=[str(n) for n in data.get("notes", [])],
            details=dict(data.get("details", {})),
        )


@dataclass(slots=True)
class EnvironmentInfo:
    """Sanitized runtime environment metadata."""

    python_version: str
    platform: str
    cwd: str
    executable_name: str
    git_branch: str | None = None
    git_sha: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "python_version": self.python_version,
            "platform": self.platform,
            "cwd": self.cwd,
            "executable_name": self.executable_name,
        }
        if self.git_branch:
            data["git_branch"] = self.git_branch
        if self.git_sha:
            data["git_sha"] = self.git_sha
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnvironmentInfo:
        return cls(
            python_version=str(data.get("python_version", "")),
            platform=str(data.get("platform", "")),
            cwd=str(data.get("cwd", "")),
            executable_name=str(data.get("executable_name", "")),
            git_branch=data.get("git_branch"),
            git_sha=data.get("git_sha"),
        )


@dataclass(slots=True)
class RedactionReport:
    """Count of redacted items grouped by reason (never stores secret values)."""

    total: int = 0
    by_reason: dict[str, int] = field(default_factory=dict)

    def record(self, reason: str, count: int = 1) -> None:
        self.total += count
        self.by_reason[reason] = self.by_reason.get(reason, 0) + count

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "by_reason": dict(self.by_reason),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RedactionReport:
        raw_by = data.get("by_reason", {})
        by_reason = {str(k): int(v) for k, v in raw_by.items()} if isinstance(raw_by, dict) else {}
        return cls(total=int(data.get("total", 0)), by_reason=by_reason)


@dataclass(slots=True)
class CrashCapsule:
    """A complete, LLM-ready diagnostic crash capsule."""

    capsule_id: str
    created_at: str
    environment: EnvironmentInfo
    exception_chain: list[ExceptionNode]
    frames: list[FrameSnapshot]
    schema_version: str = SCHEMA_VERSION
    collapsed_library_frames: int = 0
    request_context: dict[str, Any] | None = None
    test_context: dict[str, Any] | None = None
    tags: dict[str, str] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    redaction: RedactionReport = field(default_factory=RedactionReport)
    token_estimate: int = 0
    max_tokens: int = 1800
    truncated: bool = False

    @property
    def primary_exception(self) -> ExceptionNode:
        """Return the primary (outermost) exception node."""
        for node in self.exception_chain:
            if node.relation == "primary":
                return node
        if self.exception_chain:
            return self.exception_chain[0]
        return ExceptionNode(exc_type="Exception", module="builtins", message="")

    @property
    def primary_frame(self) -> FrameSnapshot | None:
        """Return the innermost user-code frame, or the innermost frame overall."""
        for frame in reversed(self.frames):
            if frame.is_user_code:
                return frame
        return self.frames[-1] if self.frames else None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema_version": self.schema_version,
            "capsule_id": self.capsule_id,
            "created_at": self.created_at,
            "environment": self.environment.to_dict(),
            "exception_chain": [n.to_dict() for n in self.exception_chain],
            "frames": [f.to_dict() for f in self.frames],
            "collapsed_library_frames": self.collapsed_library_frames,
            "redaction": self.redaction.to_dict(),
            "token_estimate": self.token_estimate,
            "max_tokens": self.max_tokens,
            "truncated": self.truncated,
        }
        if self.request_context:
            data["request_context"] = self.request_context
        if self.test_context:
            data["test_context"] = self.test_context
        if self.tags:
            data["tags"] = dict(self.tags)
        if self.extra:
            data["extra"] = self.extra
        return data

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize the capsule to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, default=str)

    def to_markdown(self, *, max_tokens: int | None = None) -> str:
        """Render the capsule as compact, LLM-optimized Markdown."""
        from crashcapsule.formatters import format_markdown

        return format_markdown(self, max_tokens=max_tokens)

    def save(
        self,
        store_dir: Path | str | None = None,
        *,
        max_stored: int | None = None,
    ) -> Path:
        """Persist this capsule to the local ring-buffer store."""
        from crashcapsule.config import CapsuleConfig
        from crashcapsule.storage import CapsuleStore

        cfg = CapsuleConfig.from_env()
        target_dir = Path(store_dir) if store_dir is not None else cfg.store_dir
        limit = max_stored if max_stored is not None else cfg.max_stored
        store = CapsuleStore(target_dir, max_stored=limit)
        return store.save(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CrashCapsule:
        env_raw = data.get("environment", {})
        env = EnvironmentInfo.from_dict(env_raw if isinstance(env_raw, dict) else {})
        exc_chain = [
            ExceptionNode.from_dict(n)
            for n in data.get("exception_chain", [])
            if isinstance(n, dict)
        ]
        frames = [FrameSnapshot.from_dict(f) for f in data.get("frames", []) if isinstance(f, dict)]
        redaction_raw = data.get("redaction", {})
        redaction = RedactionReport.from_dict(
            redaction_raw if isinstance(redaction_raw, dict) else {}
        )
        raw_tags = data.get("tags", {})
        tags = {str(k): str(v) for k, v in raw_tags.items()} if isinstance(raw_tags, dict) else {}
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            capsule_id=str(data.get("capsule_id", "")),
            created_at=str(data.get("created_at", "")),
            environment=env,
            exception_chain=exc_chain,
            frames=frames,
            collapsed_library_frames=int(data.get("collapsed_library_frames", 0)),
            request_context=data.get("request_context"),
            test_context=data.get("test_context"),
            tags=tags,
            extra=dict(data.get("extra", {})) if isinstance(data.get("extra"), dict) else {},
            redaction=redaction,
            token_estimate=int(data.get("token_estimate", 0)),
            max_tokens=int(data.get("max_tokens", 1800)),
            truncated=bool(data.get("truncated", False)),
        )

    @classmethod
    def from_json(cls, raw: str) -> CrashCapsule:
        """Deserialize a capsule from a JSON string."""
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Invalid CrashCapsule JSON payload")
        return cls.from_dict(parsed)

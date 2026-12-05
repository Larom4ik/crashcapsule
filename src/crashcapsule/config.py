"""Configuration model and environment variable resolution for CrashCapsule."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


@dataclass(slots=True)
class CapsuleConfig:
    """Runtime configuration controlling capture, redaction, budgeting, and storage.

    All fields have safe, production-ready defaults and can be overridden via
    arguments or ``CRASHCAPSULE_*`` environment variables.
    """

    max_tokens: int = 1800
    store_dir: Path = field(default_factory=lambda: Path(".crashcapsule"))
    max_stored: int = 50
    context_lines: int = 5
    max_frames: int = 20
    max_vars_per_frame: int = 16
    max_depth: int = 4
    max_items: int = 8
    max_string_length: int = 240
    redact_secrets: bool = True
    redact_env_secrets: bool = True
    redact_pii: bool = False
    redact_high_entropy: bool = True
    extra_secret_keys: tuple[str, ...] = ()
    extra_secret_values: tuple[str, ...] = ()
    include_library_locals: bool = False
    include_git_info: bool = True
    print_hint: bool = True
    project_root: Path | None = None

    def __post_init__(self) -> None:
        self.store_dir = Path(self.store_dir)
        if self.project_root is not None:
            self.project_root = Path(self.project_root)

        if self.max_tokens < 200:
            raise ValueError("max_tokens must be at least 200")
        if self.max_stored < 1:
            raise ValueError("max_stored must be at least 1")
        if self.context_lines < 1:
            raise ValueError("context_lines must be at least 1")
        if self.max_frames < 1:
            raise ValueError("max_frames must be at least 1")
        if self.max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if self.max_items < 1:
            raise ValueError("max_items must be at least 1")
        if self.max_string_length < 16:
            raise ValueError("max_string_length must be at least 16")

    @classmethod
    def from_env(cls) -> CapsuleConfig:
        """Build a configuration using ``CRASHCAPSULE_*`` environment overrides."""
        store_dir_raw = os.environ.get("CRASHCAPSULE_DIR", ".crashcapsule")
        project_root_raw = os.environ.get("CRASHCAPSULE_PROJECT_ROOT")
        extra_keys_raw = os.environ.get("CRASHCAPSULE_SECRET_KEYS", "")
        extra_keys = tuple(k.strip() for k in extra_keys_raw.split(",") if k.strip())

        return cls(
            max_tokens=_env_int("CRASHCAPSULE_MAX_TOKENS", 1800),
            store_dir=Path(store_dir_raw),
            max_stored=_env_int("CRASHCAPSULE_MAX_STORED", 50),
            context_lines=_env_int("CRASHCAPSULE_CONTEXT_LINES", 5),
            max_frames=_env_int("CRASHCAPSULE_MAX_FRAMES", 20),
            max_vars_per_frame=_env_int("CRASHCAPSULE_MAX_VARS", 16),
            max_depth=_env_int("CRASHCAPSULE_MAX_DEPTH", 4),
            max_items=_env_int("CRASHCAPSULE_MAX_ITEMS", 8),
            max_string_length=_env_int("CRASHCAPSULE_MAX_STRING_LENGTH", 240),
            redact_secrets=_env_bool("CRASHCAPSULE_REDACT_SECRETS", True),
            redact_env_secrets=_env_bool("CRASHCAPSULE_REDACT_ENV_SECRETS", True),
            redact_pii=_env_bool("CRASHCAPSULE_REDACT_PII", False),
            redact_high_entropy=_env_bool("CRASHCAPSULE_REDACT_ENTROPY", True),
            extra_secret_keys=extra_keys,
            include_library_locals=_env_bool("CRASHCAPSULE_INCLUDE_LIB_LOCALS", False),
            include_git_info=_env_bool("CRASHCAPSULE_INCLUDE_GIT_INFO", True),
            print_hint=_env_bool("CRASHCAPSULE_PRINT_HINT", True),
            project_root=Path(project_root_raw) if project_root_raw else None,
        )

    def resolved_project_root(self) -> Path:
        """Return the effective workspace root used to classify user code frames."""
        if self.project_root is not None:
            return self.project_root.resolve()
        return Path.cwd().resolve()

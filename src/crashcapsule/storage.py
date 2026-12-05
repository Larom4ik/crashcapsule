"""Local ring-buffer storage and capsule diffing with safe permissions and auto-.gitignore."""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from crashcapsule.models import CrashCapsule

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_STORE_LOCK = threading.RLock()


@dataclass(slots=True)
class CapsuleIndexEntry:
    """Compact index record stored in ``index.json`` for fast listing and filtering."""

    capsule_id: str
    created_at: str
    exc_type: str
    message: str
    location: str
    token_estimate: int
    tags: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "capsule_id": self.capsule_id,
            "created_at": self.created_at,
            "exc_type": self.exc_type,
            "message": self.message,
            "location": self.location,
            "token_estimate": self.token_estimate,
            "tags": dict(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CapsuleIndexEntry:
        raw_tags = data.get("tags", {})
        tags = {str(k): str(v) for k, v in raw_tags.items()} if isinstance(raw_tags, dict) else {}
        return cls(
            capsule_id=str(data.get("capsule_id", "")),
            created_at=str(data.get("created_at", "")),
            exc_type=str(data.get("exc_type", "Exception")),
            message=str(data.get("message", "")),
            location=str(data.get("location", "")),
            token_estimate=int(data.get("token_estimate", 0)),
            tags=tags,
        )


def _chmod_private(path: Path, is_dir: bool = False) -> None:
    if os.name != "posix":
        return
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700 if is_dir else 0o600)


def _atomic_write_text(path: Path, content: str) -> None:
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    _chmod_private(tmp_path, is_dir=False)
    os.replace(tmp_path, path)


class CapsuleStore:
    """Thread-safe local ring-buffer persistence for ``CrashCapsule`` artifacts."""

    def __init__(self, store_dir: Path | str = ".crashcapsule", *, max_stored: int = 50) -> None:
        self.store_dir = Path(store_dir)
        self.max_stored = max(1, max_stored)

    @property
    def index_path(self) -> Path:
        return self.store_dir / "index.json"

    def _ensure_dir(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        _chmod_private(self.store_dir, is_dir=True)
        gitignore = self.store_dir / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(
                "# Automatically created by CrashCapsule to prevent committing crash dumps.\n*\n",
                encoding="utf-8",
            )

    def _capsule_path(self, capsule_id: str) -> Path:
        if not _SAFE_ID_RE.match(capsule_id):
            raise ValueError(f"Invalid capsule ID: {capsule_id!r}")
        return self.store_dir / f"{capsule_id}.json"

    def _load_index_unlocked(self) -> list[CapsuleIndexEntry]:
        if not self.index_path.is_file():
            return []
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [CapsuleIndexEntry.from_dict(item) for item in raw if isinstance(item, dict)]
        except Exception:
            return []
        return []

    def _save_index_unlocked(self, entries: list[CapsuleIndexEntry]) -> None:
        payload = json.dumps([e.to_dict() for e in entries], indent=2, ensure_ascii=False)
        _atomic_write_text(self.index_path, payload)

    def save(self, capsule: CrashCapsule) -> Path:
        """Save a capsule atomically, update the index, and prune old entries."""
        with _STORE_LOCK:
            self._ensure_dir()
            target = self._capsule_path(capsule.capsule_id)
            _atomic_write_text(target, capsule.to_json(indent=2))

            pframe = capsule.primary_frame
            location = (
                f"{pframe.filename}:{pframe.lineno} ({pframe.function})" if pframe else "<unknown>"
            )
            primary_exc = capsule.primary_exception
            entry = CapsuleIndexEntry(
                capsule_id=capsule.capsule_id,
                created_at=capsule.created_at,
                exc_type=primary_exc.exc_type,
                message=primary_exc.message[:140],
                location=location,
                token_estimate=capsule.token_estimate,
                tags=dict(capsule.tags),
            )

            entries = [e for e in self._load_index_unlocked() if e.capsule_id != capsule.capsule_id]
            entries.insert(0, entry)

            # Enforce ring-buffer limit
            evicted = entries[self.max_stored :]
            entries = entries[: self.max_stored]
            for old in evicted:
                try:
                    old_path = self._capsule_path(old.capsule_id)
                    if old_path.exists():
                        old_path.unlink()
                except Exception:
                    pass

            self._save_index_unlocked(entries)
            return target

    def list_entries(
        self,
        *,
        limit: int = 20,
        exc_type: str | None = None,
    ) -> list[CapsuleIndexEntry]:
        """Return recent crash index entries, newest first."""
        with _STORE_LOCK:
            entries = self._load_index_unlocked()
            if exc_type:
                needle = exc_type.strip().lower()
                entries = [e for e in entries if needle in e.exc_type.lower()]
            return entries[: max(0, limit)]

    def load(self, capsule_id: str) -> CrashCapsule | None:
        """Load a specific capsule by ID, or ``'latest'`` for the most recent crash."""
        with _STORE_LOCK:
            if capsule_id == "latest":
                return self.load_latest()
            try:
                path = self._capsule_path(capsule_id)
            except ValueError:
                return None
            if not path.is_file():
                return None
            try:
                return CrashCapsule.from_json(path.read_text(encoding="utf-8"))
            except Exception:
                return None

    def load_latest(self) -> CrashCapsule | None:
        """Load the most recently saved CrashCapsule, if any."""
        with _STORE_LOCK:
            entries = self._load_index_unlocked()
            for entry in entries:
                cap = self.load(entry.capsule_id)
                if cap is not None:
                    return cap
            return None

    def clear(self) -> int:
        """Delete all stored capsules and reset the index. Returns count deleted."""
        with _STORE_LOCK:
            if not self.store_dir.is_dir():
                return 0
            deleted = 0
            for json_file in self.store_dir.glob("*.json"):
                if json_file.name == "index.json":
                    continue
                try:
                    json_file.unlink()
                    deleted += 1
                except OSError:
                    pass
            if self.index_path.exists():
                with contextlib.suppress(OSError):
                    self.index_path.unlink()
            return deleted


def diff_capsules(a: CrashCapsule, b: CrashCapsule) -> dict[str, Any]:
    """Compare two CrashCapsules to highlight root-cause and runtime state changes."""
    exc_a = a.primary_exception
    exc_b = b.primary_exception
    frame_a = a.primary_frame
    frame_b = b.primary_frame

    loc_a = f"{frame_a.filename}:{frame_a.lineno} ({frame_a.function})" if frame_a else "<none>"
    loc_b = f"{frame_b.filename}:{frame_b.lineno} ({frame_b.function})" if frame_b else "<none>"

    locals_a = frame_a.locals if frame_a else {}
    locals_b = frame_b.locals if frame_b else {}

    all_keys = sorted(set(locals_a.keys()) | set(locals_b.keys()))
    changed_vars: dict[str, dict[str, str | None]] = {}
    for key in all_keys:
        va = locals_a.get(key)
        vb = locals_b.get(key)
        sum_a = va.summary if va else None
        sum_b = vb.summary if vb else None
        if sum_a != sum_b:
            changed_vars[key] = {"before": sum_a, "after": sum_b}

    return {
        "capsule_a": a.capsule_id,
        "capsule_b": b.capsule_id,
        "same_exception_type": exc_a.exc_type == exc_b.exc_type,
        "exception_a": f"{exc_a.exc_type}: {exc_a.message}",
        "exception_b": f"{exc_b.exc_type}: {exc_b.message}",
        "same_location": loc_a == loc_b,
        "location_a": loc_a,
        "location_b": loc_b,
        "changed_primary_locals": changed_vars,
    }

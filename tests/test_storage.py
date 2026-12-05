"""Tests for local ring-buffer storage, auto-.gitignore, and capsule diffing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import crashcapsule
from crashcapsule.storage import CapsuleStore, diff_capsules

if TYPE_CHECKING:
    from pathlib import Path


def _make_crash(val: int) -> crashcapsule.CrashCapsule:
    try:
        if val < 0:
            raise ValueError(f"negative value: {val}")
        _ = 100 / val
    except Exception as exc:
        return crashcapsule.capture_exception(exc)
    raise AssertionError("unreachable")


def test_store_save_load_gitignore_and_ring_buffer(tmp_path: Path) -> None:
    store_dir = tmp_path / ".crashcapsule"
    store = CapsuleStore(store_dir, max_stored=3)

    saved_ids: list[str] = []
    for i in range(5):
        cap = _make_crash(-1 - i)
        saved_ids.append(cap.capsule_id)
        path = store.save(cap)
        assert path.is_file()

    # Auto-.gitignore prevents accidental git commits
    gitignore = store_dir / ".gitignore"
    assert gitignore.is_file()
    assert "*" in gitignore.read_text(encoding="utf-8")

    # Only the 3 newest capsules survive ring-buffer eviction
    entries = store.list_entries(limit=10)
    assert len(entries) == 3
    assert [e.capsule_id for e in entries] == [saved_ids[4], saved_ids[3], saved_ids[2]]

    # Oldest evicted files removed from disk
    assert store.load(saved_ids[0]) is None
    assert store.load("latest") is not None
    latest = store.load_latest()
    assert latest is not None
    assert latest.capsule_id == saved_ids[4]

    # Filter by exception type
    zero_cap = _make_crash(0)
    store.save(zero_cap)
    z_entries = store.list_entries(exc_type="ZeroDivision")
    assert len(z_entries) == 1
    assert z_entries[0].capsule_id == zero_cap.capsule_id

    # Invalid ID rejected safely (path traversal protection)
    assert store.load("../evil") is None

    # Clear wipes all capsules
    deleted = store.clear()
    assert deleted == 3
    assert store.list_entries() == []


def test_diff_capsules_highlights_exception_and_local_changes() -> None:
    cap_a = _make_crash(-5)
    cap_b = _make_crash(0)
    diff = diff_capsules(cap_a, cap_b)

    assert diff["same_exception_type"] is False
    assert "ValueError" in diff["exception_a"]
    assert "ZeroDivisionError" in diff["exception_b"]
    assert "val" in diff["changed_primary_locals"]
    assert diff["changed_primary_locals"]["val"]["before"] == "-5"
    assert diff["changed_primary_locals"]["val"]["after"] == "0"


def test_store_rejects_path_traversal_on_save(tmp_path: Path) -> None:
    cap = _make_crash(0)
    cap.capsule_id = "../../etc/passwd"
    store = CapsuleStore(tmp_path / ".crashcapsule")
    with pytest.raises(ValueError, match="Invalid capsule ID"):
        store.save(cap)

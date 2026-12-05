"""Tests for MCP server handlers, progressive frame disclosure, diffing, and SDK wiring."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

import crashcapsule
from crashcapsule.mcp_server import (
    create_mcp_server,
    handle_diagnose_prompt,
    handle_diff_crashes,
    handle_get_crash_frame,
    handle_get_latest_crash,
    handle_list_crashes,
    handle_read_crash_resource,
)
from crashcapsule.storage import CapsuleStore

if TYPE_CHECKING:
    from pathlib import Path


def _save_two_crashes(store_dir: Path) -> tuple[str, str]:
    store = CapsuleStore(store_dir)
    ids: list[str] = []
    for divisor in (0, 0):
        try:
            numerator = 10 if not ids else 99
            _ = numerator / divisor
        except ZeroDivisionError as exc:
            cap = crashcapsule.capture_exception(exc)
            store.save(cap)
            ids.append(cap.capsule_id)
    return ids[0], ids[1]


def test_mcp_handlers_end_to_end(tmp_path: Path) -> None:
    store_dir = tmp_path / ".crashcapsule"

    # Empty store responses are clean and helpful
    assert "No CrashCapsule" in handle_read_crash_resource(store_dir, "latest")
    assert "No CrashCapsules" in handle_get_latest_crash(store_dir)

    id_a, id_b = _save_two_crashes(store_dir)

    # Resource reading
    latest_md = handle_read_crash_resource(store_dir, "latest")
    assert id_b in latest_md
    assert "ZeroDivisionError" in latest_md

    specific_md = handle_read_crash_resource(store_dir, id_a)
    assert id_a in specific_md

    # Tools
    listed = json.loads(handle_list_crashes(store_dir, limit=5, exc_type="Zero"))
    assert len(listed) == 2

    latest_json = json.loads(handle_get_latest_crash(store_dir, output_format="json"))
    assert latest_json["capsule_id"] == id_b

    frame_json = json.loads(handle_get_crash_frame(store_dir, id_b, 0))
    assert frame_json["index"] == 0
    assert "locals" in frame_json

    missing_frame = json.loads(handle_get_crash_frame(store_dir, id_b, 999))
    assert "error" in missing_frame

    diff_json = json.loads(handle_diff_crashes(store_dir, id_a, id_b))
    assert diff_json["changed_primary_locals"]["numerator"] == {"before": "10", "after": "99"}

    # Prompt
    prompt_text = handle_diagnose_prompt(store_dir)
    assert "root cause" in prompt_text.lower()
    assert id_b in prompt_text


def test_create_mcp_server_registers_with_real_sdk(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    store_dir = tmp_path / ".crashcapsule"
    _save_two_crashes(store_dir)

    server = create_mcp_server(store_dir=store_dir)
    assert server is not None
    assert getattr(server, "name", None) == "crashcapsule"

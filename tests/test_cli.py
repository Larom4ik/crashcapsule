"""Tests for the crashcapsule CLI commands."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import crashcapsule
from crashcapsule.cli import main
from crashcapsule.storage import CapsuleStore

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _seed_store(store_dir: Path) -> tuple[str, str]:
    store = CapsuleStore(store_dir)
    ids: list[str] = []
    for n in (-1, 0):
        try:
            if n < 0:
                raise ValueError("bad n")
            _ = 1 / n
        except Exception as exc:
            cap = crashcapsule.capture_exception(exc)
            store.save(cap)
            ids.append(cap.capsule_id)
    return ids[0], ids[1]


def test_cli_list_show_diff_doctor_clear(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store_dir = tmp_path / ".crashcapsule"
    id_a, id_b = _seed_store(store_dir)

    # list (table + json)
    assert main(["--dir", str(store_dir), "list"]) == 0
    out = capsys.readouterr().out
    assert id_a in out and id_b in out

    assert main(["--dir", str(store_dir), "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 2

    # show latest markdown & json
    assert main(["--dir", str(store_dir), "show", "latest"]) == 0
    md = capsys.readouterr().out
    assert "ZeroDivisionError" in md

    assert main(["--dir", str(store_dir), "show", id_a, "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["capsule_id"] == id_a

    # show missing returns exit code 1
    assert main(["--dir", str(store_dir), "show", "cc_does_not_exist"]) == 1
    _ = capsys.readouterr()

    # diff
    assert main(["--dir", str(store_dir), "diff", id_a, id_b]) == 0
    diff_data = json.loads(capsys.readouterr().out)
    assert diff_data["same_exception_type"] is False

    # doctor
    assert main(["--dir", str(store_dir), "doctor"]) == 0
    doc_out = capsys.readouterr().out
    assert "mcpServers" in doc_out

    # clear
    assert main(["--dir", str(store_dir), "clear"]) == 0
    clear_out = capsys.readouterr().out
    assert "Cleared 2" in clear_out

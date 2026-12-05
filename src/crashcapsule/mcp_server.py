"""Model Context Protocol (MCP) server exposing stored CrashCapsules to AI agents.

Install optional dependency::

    pip install "crashcapsule[mcp]"

Run locally via stdio::

    crashcapsule mcp --dir .crashcapsule
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from crashcapsule.storage import CapsuleStore, diff_capsules


def _resolve_store(store_dir: Path | str) -> CapsuleStore:
    return CapsuleStore(Path(store_dir))


def handle_read_crash_resource(store_dir: Path | str, capsule_id: str) -> str:
    """Return Markdown content for ``crash://latest`` or ``crash://{capsule_id}``."""
    store = _resolve_store(store_dir)
    capsule = store.load_latest() if capsule_id == "latest" else store.load(capsule_id)
    if capsule is None:
        return f"No CrashCapsule found for `{capsule_id}` in `{store.store_dir}`."
    return capsule.to_markdown()


def handle_list_crashes(
    store_dir: Path | str,
    *,
    limit: int = 10,
    exc_type: str | None = None,
) -> str:
    """Return a compact JSON list of recent crashes."""
    store = _resolve_store(store_dir)
    entries = store.list_entries(limit=limit, exc_type=exc_type)
    return json.dumps([e.to_dict() for e in entries], indent=2, ensure_ascii=False)


def handle_get_latest_crash(
    store_dir: Path | str,
    *,
    output_format: str = "markdown",
    max_tokens: int | None = None,
) -> str:
    """Return the most recent CrashCapsule formatted as Markdown or JSON."""
    store = _resolve_store(store_dir)
    capsule = store.load_latest()
    if capsule is None:
        return "No CrashCapsules have been recorded yet."
    if output_format.lower() == "json":
        return capsule.to_json(indent=2)
    return capsule.to_markdown(max_tokens=max_tokens)


def handle_get_crash_frame(
    store_dir: Path | str,
    capsule_id: str,
    frame_index: int,
) -> str:
    """Progressive disclosure: return full structured details for a single stack frame."""
    store = _resolve_store(store_dir)
    capsule = store.load_latest() if capsule_id == "latest" else store.load(capsule_id)
    if capsule is None:
        return json.dumps({"error": f"CrashCapsule {capsule_id!r} not found"})

    for frame in capsule.frames:
        if frame.index == frame_index:
            return json.dumps(frame.to_dict(), indent=2, ensure_ascii=False)

    available = [f.index for f in capsule.frames]
    return json.dumps(
        {
            "error": f"Frame index {frame_index} not found in {capsule.capsule_id}",
            "available_frame_indices": available,
        }
    )


def handle_diff_crashes(
    store_dir: Path | str,
    capsule_id_a: str,
    capsule_id_b: str,
) -> str:
    """Compare two CrashCapsules to inspect changes in root cause and local variables."""
    store = _resolve_store(store_dir)
    cap_a = store.load(capsule_id_a)
    cap_b = store.load(capsule_id_b)
    if cap_a is None:
        return json.dumps({"error": f"CrashCapsule {capsule_id_a!r} not found"})
    if cap_b is None:
        return json.dumps({"error": f"CrashCapsule {capsule_id_b!r} not found"})
    return json.dumps(diff_capsules(cap_a, cap_b), indent=2, ensure_ascii=False)


def handle_diagnose_prompt(store_dir: Path | str) -> str:
    """Build a structured debugging prompt pre-populated with the latest CrashCapsule."""
    latest_md = handle_read_crash_resource(store_dir, "latest")
    return (
        "You are diagnosing a Python runtime crash using a secret-redacted CrashCapsule.\n"
        "1. Identify the exact root cause from the exception chain, failing line (`>`), "
        "and AST-focused runtime variables (`★`).\n"
        "2. Check if any tensor/DataFrame shape, NaN/null, or type mismatch explains the failure.\n"
        "3. Propose the minimal, verified code fix and a targeted regression test.\n\n"
        f"{latest_md}"
    )


def _import_mcp_server_class() -> Any:
    """Import the MCP high-level server class across MCP SDK v2, v1, and standalone FastMCP."""
    import importlib

    for module_name, attr_name in (
        ("mcp.server", "MCPServer"),
        ("mcp.server.fastmcp", "FastMCP"),
        ("fastmcp", "FastMCP"),
    ):
        try:
            mod = importlib.import_module(module_name)
            cls = getattr(mod, attr_name, None)
            if cls is not None:
                return cls
        except ImportError:
            continue

    raise ImportError(
        "CrashCapsule MCP server requires the optional 'mcp' extra. "
        'Install it with: pip install "crashcapsule[mcp]"'
    )


def create_mcp_server(store_dir: Path | str = ".crashcapsule") -> Any:
    """Create and configure an MCP server instance backed by ``store_dir``."""
    server_cls = _import_mcp_server_class()
    resolved_dir = Path(store_dir)
    mcp = server_cls("crashcapsule")

    def resource_latest_crash() -> str:
        """Latest captured Python CrashCapsule in LLM-optimized Markdown."""
        return handle_read_crash_resource(resolved_dir, "latest")

    def resource_list_crashes() -> str:
        """JSON index of recent Python CrashCapsules."""
        return handle_list_crashes(resolved_dir, limit=25)

    def resource_crash_by_id(crash_id: str) -> str:
        """Specific captured Python CrashCapsule by its ID."""
        return handle_read_crash_resource(resolved_dir, crash_id)

    def get_latest_crash(
        output_format: str = "markdown",
        max_tokens: int = 1800,
    ) -> str:
        """Fetch the latest Python CrashCapsule (markdown or json) within a token budget."""
        return handle_get_latest_crash(
            resolved_dir,
            output_format=output_format,
            max_tokens=max_tokens,
        )

    def list_crashes(limit: int = 10, exc_type: str | None = None) -> str:
        """List recent Python crashes, optionally filtered by exception type (e.g. ValueError)."""
        return handle_list_crashes(resolved_dir, limit=limit, exc_type=exc_type)

    def get_crash_frame(crash_id: str, frame_index: int) -> str:
        """Inspect full structured details and variable metadata for one stack frame."""
        return handle_get_crash_frame(resolved_dir, crash_id, frame_index)

    def diff_crashes(crash_id_a: str, crash_id_b: str) -> str:
        """Compare two CrashCapsules to see how the exception, line, or local values changed."""
        return handle_diff_crashes(resolved_dir, crash_id_a, crash_id_b)

    def diagnose_latest_crash() -> str:
        """Structured debugging prompt pre-loaded with the latest CrashCapsule."""
        return handle_diagnose_prompt(resolved_dir)

    mcp.resource("crash://latest")(resource_latest_crash)
    mcp.resource("crash://list")(resource_list_crashes)
    mcp.resource("crash://{crash_id}")(resource_crash_by_id)
    mcp.tool()(get_latest_crash)
    mcp.tool()(list_crashes)
    mcp.tool()(get_crash_frame)
    mcp.tool()(diff_crashes)
    mcp.prompt()(diagnose_latest_crash)

    return mcp


def run_mcp_server(store_dir: Path | str = ".crashcapsule") -> None:
    """Start the CrashCapsule MCP server over stdio transport."""
    server = create_mcp_server(store_dir=store_dir)
    server.run()

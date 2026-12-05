"""Command-line interface for inspecting, diffing, clearing, and serving CrashCapsules."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from crashcapsule.config import CapsuleConfig
from crashcapsule.storage import CapsuleStore, diff_capsules

if TYPE_CHECKING:
    from collections.abc import Sequence


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crashcapsule",
        description="LLM-native Python crash capsules and local MCP postmortem server.",
    )
    parser.add_argument(
        "--dir",
        dest="store_dir",
        default=None,
        help="Path to the .crashcapsule directory (default: $CRASHCAPSULE_DIR or .crashcapsule).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List recently captured CrashCapsules.")
    p_list.add_argument("--limit", type=int, default=20, help="Maximum entries to display.")
    p_list.add_argument("--exc", dest="exc_type", default=None, help="Filter by exception type.")
    p_list.add_argument("--json", dest="as_json", action="store_true", help="Output raw JSON.")

    p_show = sub.add_parser("show", help="Display a CrashCapsule in Markdown or JSON.")
    p_show.add_argument(
        "capsule_id",
        nargs="?",
        default="latest",
        help="Capsule ID to show (default: latest).",
    )
    p_show.add_argument(
        "--format",
        choices=("md", "markdown", "json"),
        default="md",
        help="Output format (default: md).",
    )
    p_show.add_argument(
        "--tokens",
        type=int,
        default=None,
        help="Re-compact Markdown output to a custom token budget.",
    )

    p_diff = sub.add_parser("diff", help="Compare two CrashCapsules.")
    p_diff.add_argument("capsule_id_a", help="First (older) capsule ID.")
    p_diff.add_argument("capsule_id_b", help="Second (newer) capsule ID, or 'latest'.")

    sub.add_parser("clear", help="Delete all stored CrashCapsules.")

    sub.add_parser("mcp", help="Start the local MCP server (stdio) for AI agents.")

    sub.add_parser("doctor", help="Check environment, optional extras, and print MCP config.")

    return parser


def _resolve_store_dir(cli_dir: str | None) -> Path:
    if cli_dir:
        return Path(cli_dir)
    return CapsuleConfig.from_env().store_dir


def _cmd_list(store: CapsuleStore, *, limit: int, exc_type: str | None, as_json: bool) -> int:
    entries = store.list_entries(limit=limit, exc_type=exc_type)
    if as_json:
        print(json.dumps([e.to_dict() for e in entries], indent=2, ensure_ascii=False))
        return 0
    if not entries:
        print(f"No CrashCapsules found in {store.store_dir}.")
        return 0
    print(f"{'ID':<26} {'EXCEPTION':<22} {'TOKENS':>7}  {'LOCATION'}")
    print("-" * 86)
    for e in entries:
        exc_short = e.exc_type[:21]
        print(f"{e.capsule_id:<26} {exc_short:<22} {e.token_estimate:>7}  {e.location}")
    return 0


def _cmd_show(
    store: CapsuleStore,
    *,
    capsule_id: str,
    fmt: str,
    max_tokens: int | None,
) -> int:
    capsule = store.load_latest() if capsule_id == "latest" else store.load(capsule_id)
    if capsule is None:
        print(f"CrashCapsule not found: {capsule_id}", file=sys.stderr)
        return 1
    if fmt == "json":
        print(capsule.to_json(indent=2))
    else:
        print(capsule.to_markdown(max_tokens=max_tokens))
    return 0


def _cmd_diff(store: CapsuleStore, id_a: str, id_b: str) -> int:
    cap_a = store.load(id_a)
    cap_b = store.load(id_b)
    if cap_a is None:
        print(f"CrashCapsule not found: {id_a}", file=sys.stderr)
        return 1
    if cap_b is None:
        print(f"CrashCapsule not found: {id_b}", file=sys.stderr)
        return 1
    print(json.dumps(diff_capsules(cap_a, cap_b), indent=2, ensure_ascii=False))
    return 0


def _cmd_clear(store: CapsuleStore) -> int:
    count = store.clear()
    print(f"Cleared {count} CrashCapsule(s) from {store.store_dir}.")
    return 0


def _cmd_mcp(store: CapsuleStore) -> int:
    from crashcapsule.mcp_server import run_mcp_server

    try:
        run_mcp_server(store_dir=store.store_dir)
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _cmd_doctor(store: CapsuleStore) -> int:
    optional_pkgs = ("mcp", "tiktoken", "pytest", "numpy", "pandas", "polars", "torch", "pydantic")
    detected = {pkg: importlib.util.find_spec(pkg) is not None for pkg in optional_pkgs}
    count = len(store.list_entries(limit=1000))
    print("CrashCapsule Doctor")
    print("=" * 40)
    print(f"Python:        {platform.python_version()}")
    print(f"Platform:      {platform.system()} {platform.release()}")
    print(f"Store dir:     {store.store_dir.resolve()}")
    print(f"Stored count:  {count}")
    print("Optional integrations detected:")
    for pkg, present in detected.items():
        mark = "OK" if present else "--"
        print(f"  [{mark}] {pkg}")

    mcp_snippet = {
        "mcpServers": {
            "crashcapsule": {
                "command": "crashcapsule",
                "args": ["--dir", str(store.store_dir.resolve()), "mcp"],
            }
        }
    }
    print("\nMCP client config snippet (Cursor / Claude Code / Antigravity / VS Code):")
    print(json.dumps(mcp_snippet, indent=2, ensure_ascii=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``crashcapsule`` / ``ccap`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    store = CapsuleStore(_resolve_store_dir(args.store_dir))

    if args.command == "list":
        return _cmd_list(store, limit=args.limit, exc_type=args.exc_type, as_json=args.as_json)
    if args.command == "show":
        return _cmd_show(
            store,
            capsule_id=args.capsule_id,
            fmt=args.format,
            max_tokens=args.tokens,
        )
    if args.command == "diff":
        return _cmd_diff(store, args.capsule_id_a, args.capsule_id_b)
    if args.command == "clear":
        return _cmd_clear(store)
    if args.command == "mcp":
        return _cmd_mcp(store)
    if args.command == "doctor":
        return _cmd_doctor(store)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

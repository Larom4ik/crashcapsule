"""Shared pytest fixtures for CrashCapsule tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import crashcapsule
from crashcapsule.summarizers import clear_custom_summarizers

if TYPE_CHECKING:
    from collections.abc import Iterator

pytest_plugins = ["pytester"]


@pytest.fixture(autouse=True)
def _clean_global_state() -> Iterator[None]:
    """Ensure global hooks and custom summarizers are isolated between tests."""
    yield
    crashcapsule.uninstall()
    clear_custom_summarizers()

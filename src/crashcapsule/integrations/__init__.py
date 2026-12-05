"""Native zero-dependency integrations for pytest, ASGI, and WSGI."""

from crashcapsule.integrations.asgi import CrashCapsuleASGIMiddleware
from crashcapsule.integrations.wsgi import CrashCapsuleWSGIMiddleware

__all__ = [
    "CrashCapsuleASGIMiddleware",
    "CrashCapsuleWSGIMiddleware",
]

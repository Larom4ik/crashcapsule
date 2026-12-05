"""Defense-in-depth secret and PII redaction pipeline.

Redaction runs *before* capsule serialization or persistence and combines:
1. Key/variable-name classification (boundary-aware to avoid false positives like ``max_tokens``).
2. Pattern-based detection for cloud/API keys, JWTs, PEM private keys, and auth headers.
3. Exact-value environment secret fingerprinting from ``os.environ``.
4. URL credential and secret query parameter masking.
5. Optional high-entropy string detection and optional PII masking (emails, IPs, credit cards).
"""

from __future__ import annotations

import math
import os
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from crashcapsule.models import RedactionReport

if TYPE_CHECKING:
    from crashcapsule.config import CapsuleConfig

# Exact normalized tokens (split on _, -, ., camelCase) that identify secret fields.
_SECRET_SEGMENTS: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "passphrase",
        "secret",
        "secrets",
        "apikey",
        "cookie",
        "cookies",
        "credential",
        "credentials",
        "creds",
        "dsn",
        "jwt",
        "bearer",
        "authorization",
        "privatekey",
        "accesskey",
        "secretkey",
        "signingkey",
        "encryptionkey",
        "masterkey",
        "sessionid",
        "csrf",
        "xsrf",
        "pem",
        "cert",
        "oauth",
    }
)

# Multi-segment compound names that denote secrets when paired together.
_SECRET_COMPOUNDS: frozenset[tuple[str, str]] = frozenset(
    {
        ("api", "key"),
        ("api", "token"),
        ("access", "key"),
        ("access", "token"),
        ("refresh", "token"),
        ("id", "token"),
        ("auth", "token"),
        ("auth", "key"),
        ("auth", "header"),
        ("auth", "headers"),
        ("client", "secret"),
        ("private", "key"),
        ("secret", "key"),
        ("signing", "key"),
        ("encryption", "key"),
        ("master", "key"),
        ("session", "id"),
        ("session", "key"),
        ("session", "token"),
        ("bot", "token"),
        ("bearer", "token"),
        ("ssh", "key"),
        ("webhook", "secret"),
        ("webhook", "url"),
        ("connection", "string"),
        ("conn", "str"),
        ("db", "url"),
        ("database", "url"),
        ("redis", "url"),
        ("set", "cookie"),
        ("x", "api"),
    }
)

# Non-secret words that often contain "token" or "auth" as substrings.
_SAFE_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "max_tokens",
        "min_tokens",
        "num_tokens",
        "total_tokens",
        "token_count",
        "token_limit",
        "token_budget",
        "token_estimate",
        "token_id",
        "token_ids",
        "tokenizer",
        "tokens",
        "author",
        "authors",
        "authority",
        "public_key",
        "pubkey",
        "key_name",
        "key_error",
        "primary_key",
        "sort_key",
    }
)

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_HEX_HASH_RE = re.compile(r"^[0-9a-fA-F]{32,64}$")

# Ordered pattern matchers: (reason, compiled_regex)
_SECRET_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pem_private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
    ),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("stripe_key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{16,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("pypi_token", re.compile(r"\bpypi-[A-Za-z0-9_-]{20,}\b")),
    ("telegram_token", re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    (
        "auth_header",
        re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{12,}"),
    ),
    (
        "url_credentials",
        re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:)([^/\s@]+)(@)"),
    ),
    (
        "inline_secret_assignment",
        re.compile(
            r"(?i)\b(password|passwd|api_key|apikey|secret_key|access_token|auth_token|client_secret)"
            r"(\s*[=:]\s*['\"]?)([^\s'\",;}{&#]{6,})(['\"]?)"
        ),
    ),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")


def _split_name_segments(name: str) -> list[str]:
    spaced = _CAMEL_BOUNDARY_RE.sub("_", name)
    parts = re.split(r"[^A-Za-z0-9]+", spaced.lower())
    return [p for p in parts if p]


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _looks_like_high_entropy_secret(text: str) -> bool:
    """Detect standalone high-entropy secret strings while avoiding common false positives."""
    candidate = text.strip()
    if len(candidate) < 24 or len(candidate) > 256:
        return False
    if any(ch.isspace() for ch in candidate):
        return False
    # Avoid redacting file paths, URLs, module names, UUIDs, or plain hex digests
    if "/" in candidate or "\\" in candidate or "://" in candidate:
        return False
    if _UUID_RE.match(candidate) or _HEX_HASH_RE.match(candidate):
        return False
    has_lower = any(c.islower() for c in candidate)
    has_upper = any(c.isupper() for c in candidate)
    has_digit = any(c.isdigit() for c in candidate)
    if sum((has_lower, has_upper, has_digit)) < 3:
        return False
    return _shannon_entropy(candidate) >= 4.2


class SecretRedactor:
    """Stateful redactor that sanitizes keys, strings, URLs, and tracks redaction counts."""

    def __init__(self, config: CapsuleConfig) -> None:
        self.config = config
        self.report = RedactionReport()
        self._extra_keys: frozenset[str] = frozenset(
            k.strip().lower() for k in config.extra_secret_keys if k.strip()
        )
        self._env_secret_values: tuple[str, ...] = self._collect_secret_values()

    def _collect_secret_values(self) -> tuple[str, ...]:
        values: set[str] = set()
        for v in self.config.extra_secret_values:
            if len(v) >= 6:
                values.add(v)
        if self.config.redact_secrets and self.config.redact_env_secrets:
            for env_key, env_val in os.environ.items():
                if len(env_val) >= 8 and self.is_secret_key(env_key):
                    values.add(env_val)
        # Longest-first replacement prevents partial prefix collisions.
        return tuple(sorted(values, key=len, reverse=True))

    def is_secret_key(self, name: str) -> bool:
        """Return True if a variable, header, or dictionary key name indicates a secret."""
        normalized = name.strip().lower()
        if not normalized or normalized in _SAFE_EXACT_NAMES:
            return False
        if normalized in self._extra_keys:
            return True

        segments = _split_name_segments(name)
        if not segments:
            return False

        # Check standalone secret segments
        for seg in segments:
            if seg in _SECRET_SEGMENTS or seg in self._extra_keys:
                return True

        # Check standalone "token" only when not a harmless token-metric identifier
        if "token" in segments and not any(
            s in {"count", "limit", "budget", "estimate", "max", "min", "num", "id", "ids"}
            for s in segments
        ):
            return True

        # Check adjacent and unordered pairs against known secret compounds
        seg_set = set(segments)
        return any(first in seg_set and second in seg_set for first, second in _SECRET_COMPOUNDS)

    def redact_key_value(self, key: str) -> str:
        """Return a standard redaction placeholder for a secret-named key."""
        self.report.record("secret_key")
        return f"[REDACTED:key={key}]"

    def redact_url(self, url: str) -> str:
        """Mask embedded passwords and secret query parameters in a URL."""
        if not self.config.redact_secrets or not url:
            return url
        try:
            parts = urlsplit(url)
        except Exception:
            return self.redact_text(url)

        netloc = parts.netloc
        if parts.password is not None:
            host = parts.hostname or ""
            if ":" in host:
                host = f"[{host}]"
            user = parts.username or ""
            port = f":{parts.port}" if parts.port is not None else ""
            netloc = f"{user}:[REDACTED]@{host}{port}"
            self.report.record("url_credentials")

        query = parts.query
        if query:
            pairs = parse_qsl(query, keep_blank_values=True)
            redacted_pairs: list[tuple[str, str]] = []
            changed = False
            for k, v in pairs:
                if self.is_secret_key(k):
                    redacted_pairs.append((k, "REDACTED"))
                    self.report.record("url_query_secret")
                    changed = True
                else:
                    cleaned = self.redact_text(v)
                    if cleaned != v:
                        changed = True
                    redacted_pairs.append((k, cleaned))
            if changed:
                query = urlencode(redacted_pairs).replace("=REDACTED", "=[REDACTED]")

        rebuilt = urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))
        return self.redact_text(rebuilt)

    def redact_text(self, text: str) -> str:
        """Apply all configured redaction passes to an arbitrary text string."""
        if not text:
            return text

        result = text

        if self.config.redact_secrets:
            # 1. Exact env/configured secret value fingerprinting
            for secret_val in self._env_secret_values:
                if secret_val in result:
                    occurrences = result.count(secret_val)
                    result = result.replace(secret_val, "[REDACTED:env_secret]")
                    self.report.record("env_secret", occurrences)

            # 2. Known token/secret patterns
            for reason, pattern in _SECRET_VALUE_PATTERNS:
                if reason == "url_credentials":

                    def _mask_url_cred(match: re.Match[str]) -> str:
                        self.report.record("url_credentials")
                        return f"{match.group(1)}[REDACTED]{match.group(3)}"

                    result = pattern.sub(_mask_url_cred, result)
                elif reason == "auth_header":

                    def _mask_auth(match: re.Match[str]) -> str:
                        self.report.record("auth_header")
                        return f"{match.group(1)} [REDACTED:auth_header]"

                    result = pattern.sub(_mask_auth, result)
                elif reason == "inline_secret_assignment":

                    def _mask_inline(match: re.Match[str]) -> str:
                        val = match.group(3)
                        if val.startswith(("[REDACTED", "%5BREDACTED")):
                            return match.group(0)
                        self.report.record("inline_secret")
                        return f"{match.group(1)}{match.group(2)}[REDACTED]{match.group(4)}"

                    result = pattern.sub(_mask_inline, result)
                else:

                    def _mask_token(match: re.Match[str], r: str = reason) -> str:
                        self.report.record(r)
                        return f"[REDACTED:{r}]"

                    result = pattern.sub(_mask_token, result)

            # 3. High-entropy standalone secret string check
            if self.config.redact_high_entropy and _looks_like_high_entropy_secret(result):
                self.report.record("high_entropy")
                return "[REDACTED:high_entropy]"

        if self.config.redact_pii:
            result = self._redact_pii(result)

        return result

    def _redact_pii(self, text: str) -> str:
        def _mask_email(match: re.Match[str]) -> str:
            self.report.record("pii_email")
            return "[REDACTED:email]"

        def _mask_ip(match: re.Match[str]) -> str:
            ip = match.group(0)
            octets = ip.split(".")
            if all(0 <= int(o) <= 255 for o in octets) and not ip.startswith("127."):
                self.report.record("pii_ip")
                return "[REDACTED:ip]"
            return ip

        def _mask_card(match: re.Match[str]) -> str:
            digits = re.sub(r"[^0-9]", "", match.group(0))
            if _luhn_valid(digits):
                self.report.record("pii_card")
                return "[REDACTED:card]"
            return match.group(0)

        text = _EMAIL_RE.sub(_mask_email, text)
        text = _CARD_RE.sub(_mask_card, text)
        text = _IPV4_RE.sub(_mask_ip, text)
        return text

    def redact_mapping(self, mapping: dict[str, Any]) -> dict[str, Any]:
        """Recursively redact a JSON-like dictionary."""
        cleaned: dict[str, Any] = {}
        for k, v in mapping.items():
            key_str = str(k)
            if self.config.redact_secrets and self.is_secret_key(key_str):
                cleaned[key_str] = self.redact_key_value(key_str)
            else:
                cleaned[key_str] = self.redact_any(v)
        return cleaned

    def redact_any(self, value: Any) -> Any:
        """Recursively redact strings inside dicts, lists, and tuples."""
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            return self.redact_mapping(value)
        if isinstance(value, list):
            return [self.redact_any(item) for item in value]
        if isinstance(value, tuple):
            return [self.redact_any(item) for item in value]
        return value

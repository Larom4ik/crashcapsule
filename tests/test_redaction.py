"""Exhaustive tests for defense-in-depth secret and PII redaction."""

from __future__ import annotations

import pytest

from crashcapsule.config import CapsuleConfig
from crashcapsule.redaction import SecretRedactor


def test_secret_key_detection_and_false_positive_guards() -> None:
    redactor = SecretRedactor(CapsuleConfig())

    # Must be treated as secrets
    for key in (
        "password",
        "userPassword",
        "DB_PASSWD",
        "api_key",
        "x-api-key",
        "OPENAI_API_KEY",
        "access_token",
        "refreshToken",
        "client_secret",
        "Authorization",
        "set-cookie",
        "private_key",
        "database_url",
        "session_id",
        "bot_token",
        "jwt",
    ):
        assert redactor.is_secret_key(key), f"Expected {key!r} to be flagged as secret"

    # Must NOT be false positives
    for safe_key in (
        "max_tokens",
        "token_count",
        "token_budget",
        "tokenizer",
        "author",
        "authority",
        "public_key",
        "primary_key",
        "sort_key",
        "username",
        "batch_size",
        "learning_rate",
    ):
        assert not redactor.is_secret_key(safe_key), f"False positive on {safe_key!r}"


@pytest.mark.parametrize(
    ("secret", "expected_marker"),
    [
        ("".join(["sk-ant-", "api03-", "abcdefghijklmnopqrstuvwxyz12345"]), "anthropic_key"),
        ("".join(["sk-proj-", "abcdefghijklmnopqrstuvwxyz1234567890"]), "openai_key"),
        ("".join(["ghp_", "1234567890abcdef", "1234567890abcdef1234"]), "github_token"),
        ("".join(["github_pat_", "11ABCDEFG_", "0123456789abcdef0123456789"]), "github_pat"),
        ("".join(["AKIA", "IOSFODNN7EXAMPLE"]), "aws_access_key"),
        ("".join(["AIza", "SyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe"]), "google_api_key"),
        ("".join(["sk_live_", "51H7xYzAbCdEfGhIjKlMnOpQr"]), "stripe_key"),
        ("".join(["xoxb-", "123456789012-", "123456789012-", "abcdefghijklmnop"]), "slack_token"),
        ("".join(["hf_", "abcdefghijklmnopqrstuvwxyz12345678"]), "hf_token"),
        ("".join(["pypi-", "AgEIcHlwaS5vcmcCJDEyMzQ1Njc4LTkwYWItY2RlZg"]), "pypi_token"),
        ("".join(["123456789", ":", "ABCdefGHIjklMNOpqrsTUVwxyz012345678"]), "telegram_token"),
        (
            ".".join(
                [
                    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
                    "eyJzdWIiOiIxMjM0NTY3ODkwIn0",
                    "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
                ]
            ),
            "jwt",
        ),
    ],
)
def test_known_token_patterns_are_redacted(secret: str, expected_marker: str) -> None:
    redactor = SecretRedactor(CapsuleConfig())
    out = redactor.redact_text(f"failed with credential {secret} in payload")
    assert secret not in out
    assert f"[REDACTED:{expected_marker}]" in out
    assert redactor.report.total >= 1


def test_pem_private_key_redacted() -> None:
    pem = "\n".join(
        [
            "-----BEGIN " + "RSA PRIVATE KEY-----",
            "MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7Mhg",
            "-----END " + "RSA PRIVATE KEY-----",
        ]
    )
    redactor = SecretRedactor(CapsuleConfig())
    out = redactor.redact_text(f"key={pem}")
    assert "MIIEowIBAAKCAQEA" not in out
    assert "[REDACTED:pem_private_key]" in out


def test_bearer_and_url_credentials_and_query_redaction() -> None:
    redactor = SecretRedactor(CapsuleConfig())
    header = redactor.redact_text("Header: Bearer super_secret_token_value_12345")
    assert "super_secret_token_value_12345" not in header
    assert "Bearer [REDACTED:auth_header]" in header

    url = redactor.redact_url(
        "postgresql://admin:Sup3rS3cret!@db.internal:5432/prod?api_key=my_key_999&mode=ro"
    )
    assert "Sup3rS3cret!" not in url
    assert "my_key_999" not in url
    assert "admin:[REDACTED]@db.internal:5432" in url
    assert "mode=ro" in url


def test_env_secret_fingerprinting(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_val = "UltraUniqueProdSecret987654321"
    monkeypatch.setenv("MY_CUSTOM_API_KEY", secret_val)
    redactor = SecretRedactor(CapsuleConfig(redact_env_secrets=True))

    # Even when stored inside a harmless variable name or error message, it must be stripped!
    cleaned = redactor.redact_text(f"Unexpected response using {secret_val}")
    assert secret_val not in cleaned
    assert "[REDACTED:env_secret]" in cleaned


def test_high_entropy_detection_avoids_paths_and_uuids() -> None:
    redactor = SecretRedactor(CapsuleConfig(redact_high_entropy=True))
    # Random-looking high-entropy standalone string should be redacted
    assert redactor.redact_text("aB9$kL2mN8pQ4rS7tU1vW5xY3zZ0") == "[REDACTED:high_entropy]"
    # Normal file path and UUID should NOT be redacted
    assert redactor.redact_text("/usr/local/lib/python3.13/site-packages/foo.py").endswith("foo.py")
    assert (
        redactor.redact_text("550e8400-e29b-41d4-a716-446655440000")
        == "550e8400-e29b-41d4-a716-446655440000"
    )


def test_optional_pii_redaction() -> None:
    redactor = SecretRedactor(CapsuleConfig(redact_pii=True))
    text = "Contact alice@example.com from 192.168.1.42 (local 127.0.0.1) card 4532-0151-1283-0366"
    out = redactor.redact_text(text)
    assert "alice@example.com" not in out
    assert "[REDACTED:email]" in out
    assert "192.168.1.42" not in out
    assert "127.0.0.1" in out  # localhost preserved
    assert "4532-0151-1283-0366" not in out
    assert "[REDACTED:card]" in out


def test_extra_secret_keys_and_values() -> None:
    cfg = CapsuleConfig(
        extra_secret_keys=("tenant_pin",),
        extra_secret_values=("CUSTOM_INTERNAL_MAGIC_999",),
    )
    redactor = SecretRedactor(cfg)
    assert redactor.is_secret_key("tenant_pin")
    out = redactor.redact_mapping({"tenant_pin": "1234", "msg": "saw CUSTOM_INTERNAL_MAGIC_999"})
    assert out["tenant_pin"] == "[REDACTED:key=tenant_pin]"
    assert "CUSTOM_INTERNAL_MAGIC_999" not in out["msg"]

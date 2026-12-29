"""Minimal .env loader and secret-redaction helpers (never prints secret values)."""

from __future__ import annotations

import os
import re
from pathlib import Path

_ENV_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_SECRET_NAME_RE = re.compile(r"(?:API_KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/=]+", re.IGNORECASE)
_KEY_VALUE_RE = re.compile(r"([\"']?(?:api[_-]?key|x-goog-api-key|x-api-key|authorization)[\"']?\s*[:=]\s*[\"']?)[^\s\"',}]+", re.IGNORECASE)


def load_dotenv(path: str | Path = ".env") -> list[str]:
    """Load unset KEY=VALUE pairs from a local .env file into os.environ.

    Returns loaded variable names only (never values).
    """
    env_path = Path(path)
    if not env_path.is_file():
        return []
    loaded: list[str] = []
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENV_LINE_RE.match(line)
        if not match:
            continue
        key, value = match.group(1), match.group(2).strip()
        if (value.startswith('"') and value.endswith('"')) or (
            value.startswith("'") and value.endswith("'")
        ):
            value = value[1:-1]
        if key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def redact_secrets(text: str) -> str:
    """Redact known secret env values and bearer/key patterns from logs or traces."""
    if not text:
        return text
    sanitized = _BEARER_RE.sub(r"\1[REDACTED]", text)
    sanitized = _KEY_VALUE_RE.sub(r"\1[REDACTED]", sanitized)
    for name, value in os.environ.items():
        if _SECRET_NAME_RE.search(name) and value and len(value) >= 8:
            sanitized = sanitized.replace(value, "[REDACTED]")
    return sanitized

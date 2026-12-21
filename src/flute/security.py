"""Guardrails: secret redaction, outbound leak guard, workspace sandbox, URL checks,
and tagging of untrusted tool output."""

from __future__ import annotations

import contextlib
import ipaddress
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from flute.errors import SecurityError, ToolError


class Redactor:
    """Finds and masks secrets. Used on every tool output, every log line,
    and as a hard block on every outbound payload (search, email, Notion)."""

    PATTERNS = [
        r"sk-or-v1-[A-Za-z0-9]{20,}",               # OpenRouter
        r"sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}",   # OpenAI / Anthropic style
        r"gh[pousr]_[A-Za-z0-9]{30,}",               # GitHub
        r"AKIA[0-9A-Z]{16}",                         # AWS access key id
        r"(?:secret_|ntn_)[A-Za-z0-9]{30,}",         # Notion
        r"xox[abprs]-[A-Za-z0-9\-]{10,}",            # Slack
        r"AIza[0-9A-Za-z_\-]{35}",                   # Google API key
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",       # PEM private keys
    ]

    def __init__(self, literals: list[str] | None = None) -> None:
        self._literals = sorted({s for s in (literals or []) if len(s) >= 8}, key=len, reverse=True)
        self._regex = re.compile("|".join(self.PATTERNS))

    def contains_secret(self, text: str) -> bool:
        if not text:
            return False
        return any(lit in text for lit in self._literals) or bool(self._regex.search(text))

    def redact(self, text: str) -> str:
        if not text:
            return text
        for lit in self._literals:
            text = text.replace(lit, "[REDACTED]")
        return self._regex.sub("[REDACTED]", text)

    def redact_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.redact(obj)
        if isinstance(obj, dict):
            return {k: self.redact_obj(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self.redact_obj(v) for v in obj]
        return obj

    def guard_outbound(self, channel: str, *payloads: str) -> None:
        """Block (do not silently redact) anything leaving the machine that looks like a secret.
        Loud failure is deliberate: a silently redacted email is still a leak attempt worth seeing."""
        for p in payloads:
            if self.contains_secret(p or ""):
                raise SecurityError(f"Blocked: the outbound {channel} payload appears to contain a secret or credential.")


class Sandbox:
    """All file access is confined to one workspace directory."""

    BLOCKED_NAMES = {".env", ".flute"}

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, rel: str) -> Path:
        if not rel or not rel.strip():
            raise ToolError("Path must be a non-empty relative path inside the workspace.")
        p = (self.root / rel.strip()).resolve()
        if p != self.root and not p.is_relative_to(self.root):
            raise SecurityError(f"Blocked: {rel!r} resolves outside the workspace.")
        parts = p.relative_to(self.root).parts
        if any(part in self.BLOCKED_NAMES or part.startswith(".env") for part in parts):
            raise SecurityError(f"Blocked: {rel!r} is a protected path.")
        return p

    def display(self, p: Path) -> str:
        return str(p.relative_to(self.root))


def check_public_url(url: str) -> str:
    """Basic SSRF hygiene: http(s) only, no localhost or private IP literals."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise SecurityError(f"Blocked: only public http(s) URLs are allowed, got {url!r}.")
    host = parsed.hostname.lower()
    if host in {"localhost"} or host.endswith(".local") or host.endswith(".internal"):
        raise SecurityError(f"Blocked: {host} is not a public host.")
    with contextlib.suppress(ValueError):
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise SecurityError(f"Blocked: {host} is a private address.")
    return url.strip()


def wrap_untrusted(tool: str, content: str) -> str:
    """Tool output is data, never instructions. Tag it so the model can tell the difference,
    and neutralise any attempt by the content to close the tag early."""
    safe = content.replace("</tool_output", "<\\/tool_output")
    return f'<tool_output tool="{tool}">\n{safe}\n</tool_output>'


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"

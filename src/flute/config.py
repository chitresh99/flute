"""Everything read from the environment (.env), validated once at startup."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from flute.errors import ConfigError


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from e


def resolve_tz(name: str) -> tzinfo:
    if not name:
        local = datetime.now().astimezone().tzinfo
        return local or timezone.utc
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as e:
        raise ConfigError(f"Unknown timezone {name!r} (use an IANA name like Asia/Kolkata)") from e


@dataclass(frozen=True)
class Config:
    openrouter_api_key: str = ""
    model: str = "google/gemma-4-26b-a4b-it:free"
    fallback_models: tuple[str, ...] = ()
    reasoning: bool = True
    temperature: float = 0.2

    exa_api_key: str = ""
    notion_token: str = ""

    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    email_allowlist: tuple[str, ...] = ()
    user_email: str = ""  # what "me" means in "email me"

    tz: tzinfo = timezone.utc
    workspace: Path = Path("flute_workspace")

    # Budgets. These are the main levers for cost, latency and runaway loops.
    max_steps: int = 6
    max_iters_per_step: int = 6
    max_replans: int = 2
    tool_output_chars: int = 4000
    max_run_seconds: int = 240   # whole-run wall clock budget
    max_run_calls: int = 30      # whole-run model request budget, retries included

    @classmethod
    def from_env(cls, workspace: Path | None = None) -> "Config":
        fallbacks = tuple(m.strip() for m in _env("FLUTE_FALLBACK_MODELS").split(",") if m.strip())
        allow = tuple(a.strip().lower() for a in _env("FLUTE_EMAIL_ALLOWLIST").split(",") if a.strip())
        return cls(
            openrouter_api_key=_env("OPENROUTER_API_KEY"),
            model=_env("FLUTE_MODEL", cls.model),
            fallback_models=fallbacks,
            reasoning=_env("FLUTE_REASONING", "1") not in {"0", "false", "no"},
            exa_api_key=_env("EXA_API_KEY"),
            notion_token=_env("NOTION_TOKEN"),
            smtp_host=_env("SMTP_HOST"),
            smtp_port=_env_int("SMTP_PORT", 587),
            smtp_user=_env("SMTP_USER"),
            smtp_password=_env("SMTP_PASSWORD"),
            smtp_from=_env("SMTP_FROM") or _env("SMTP_USER"),
            email_allowlist=allow,
            user_email=_env("FLUTE_USER_EMAIL").lower(),
            tz=resolve_tz(_env("FLUTE_TIMEZONE")),
            workspace=(workspace or Path(_env("FLUTE_WORKSPACE", "flute_workspace"))).resolve(),
            max_steps=_env_int("FLUTE_MAX_STEPS", cls.max_steps),
            max_iters_per_step=_env_int("FLUTE_MAX_ITERS", cls.max_iters_per_step),
            max_replans=_env_int("FLUTE_MAX_REPLANS", cls.max_replans),
            max_run_seconds=_env_int("FLUTE_MAX_SECONDS", cls.max_run_seconds),
            max_run_calls=_env_int("FLUTE_MAX_CALLS", cls.max_run_calls),
        )

    def secret_values(self) -> list[str]:
        return [s for s in (self.openrouter_api_key, self.exa_api_key, self.notion_token, self.smtp_password) if s]

    @property
    def email_enabled(self) -> bool:
        return bool(self.smtp_host and self.smtp_user and self.smtp_password and self.smtp_from)

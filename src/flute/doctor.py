"""`flute --check`: test configuration and connections without sending anything or calling a model."""

from __future__ import annotations

from dataclasses import dataclass

from flute.config import Config
from flute.errors import ToolError


@dataclass
class Check:
    name: str
    ok: bool | None  # None means skipped (not configured)
    detail: str


def run_checks(cfg: Config) -> list[Check]:
    checks = [
        Check("OpenRouter key", bool(cfg.openrouter_api_key),
              f"model {cfg.model}" if cfg.openrouter_api_key else "OPENROUTER_API_KEY not set"),
        Check("Exa key", bool(cfg.exa_api_key) or None,
              "set" if cfg.exa_api_key else "EXA_API_KEY not set; web_search and read_url are off"),
        Check("Timezone", True, getattr(cfg.tz, "key", str(cfg.tz))),
        Check("Workspace", True, str(cfg.workspace)),
        Check("Run budget", True, f"{cfg.max_run_seconds}s, {cfg.max_run_calls} model calls"),
    ]
    checks.append(_check_email(cfg))
    checks.append(_check_notion(cfg))
    return checks


def _check_email(cfg: Config) -> Check:
    if not cfg.email_enabled:
        return Check("Email (SMTP)", None, "SMTP settings not set; send_email is off")
    from flute.tools.mail import smtp_session
    try:
        with smtp_session(cfg):
            pass  # connect, TLS and login only; nothing is sent
    except ToolError as e:
        return Check("Email (SMTP)", False, str(e))
    who = f"; 'email me' goes to {cfg.user_email}" if cfg.user_email else "; FLUTE_USER_EMAIL not set"
    allow = f"; allowlist {', '.join(cfg.email_allowlist)}" if cfg.email_allowlist else "; no allowlist"
    return Check("Email (SMTP)", True, f"logged in to {cfg.smtp_host}:{cfg.smtp_port} as {cfg.smtp_user}{who}{allow}")


def _check_notion(cfg: Config) -> Check:
    if not cfg.notion_token:
        return Check("Notion", None, "NOTION_TOKEN not set; Notion tools are off")
    import httpx

    from flute.tools.notion import NOTION_VERSION
    try:
        r = httpx.get("https://api.notion.com/v1/users/me", timeout=15, headers={
            "Authorization": f"Bearer {cfg.notion_token}", "Notion-Version": NOTION_VERSION})
    except httpx.HTTPError as e:
        return Check("Notion", False, f"could not reach api.notion.com ({e})")
    if r.status_code != 200:
        return Check("Notion", False, f"API returned {r.status_code}: {r.text[:200]}")
    return Check("Notion", True, f"token works (bot: {r.json().get('name', 'unnamed')})")

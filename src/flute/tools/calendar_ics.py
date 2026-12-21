"""Calendar events as RFC 5545 .ics files. Works with any calendar app, no OAuth."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta, timezone

from flute import APP, __version__
from flute.errors import ToolError
from flute.tools.base import Param, Tool, ToolContext


def _escape(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def _fold(line: str) -> str:
    b, out = line.encode("utf-8"), []
    while len(b) > 75:
        cut = 75
        while (b[cut] & 0xC0) == 0x80:  # never split inside a UTF-8 sequence
            cut -= 1
        out.append(b[:cut].decode("utf-8"))
        b = b" " + b[cut:]
    out.append(b.decode("utf-8"))
    return "\r\n".join(out)


def build_ics(
    title: str,
    start: datetime,
    end: datetime,
    description: str,
    location: str,
    now: datetime,
) -> str:
    def utc(d: datetime) -> str:
        return d.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        f"PRODID:-//{APP}//{__version__}//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VEVENT",
        f"UID:{uuid.uuid4()}@{APP}",
        f"DTSTAMP:{utc(now)}",
        f"DTSTART:{utc(start)}",
        f"DTEND:{utc(end)}",
        f"SUMMARY:{_escape(title)}",
    ]
    if description:
        lines.append(f"DESCRIPTION:{_escape(description)}")
    if location:
        lines.append(f"LOCATION:{_escape(location)}")
    lines += ["END:VEVENT", "END:VCALENDAR"]
    return "\r\n".join(_fold(line) for line in lines) + "\r\n"


def _slug(s: str, n: int = 40) -> str:
    return (re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "item")[:n]


def tools(ctx: ToolContext) -> list[Tool]:
    cfg, sb = ctx.cfg, ctx.sandbox
    tz_name = getattr(cfg.tz, "key", "local time")

    def create_calendar_event(
        title: str, start: str, end: str = "", description: str = "", location: str = ""
    ) -> str:
        def parse(s: str) -> datetime:
            try:
                d = datetime.fromisoformat(s.strip())
            except ValueError as e:
                raise ToolError(
                    f"Not an ISO 8601 datetime: {s!r} (example 2026-12-20T15:00)"
                ) from e
            return d if d.tzinfo else d.replace(tzinfo=cfg.tz)

        s = parse(start)
        e = parse(end) if end else s + timedelta(hours=1)
        if e <= s:
            raise ToolError("End must be after start.")
        now = ctx.clock.now()
        p = sb.resolve(f"calendar/{s:%Y%m%d-%H%M}-{_slug(title)}.ics")
        if p.exists():
            # Idempotent: same title and start time means the same event. Never create it twice.
            ctx.add_artifact(sb.display(p))
            return f"Event already exists at {sb.display(p)}; nothing changed."
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            build_ics(title, s, e, description, location, now),
            encoding="utf-8",
            newline="",
        )
        ctx.add_artifact(sb.display(p))
        warn = "  WARNING: this start time is in the past." if s < now else ""
        return (
            f"Created {sb.display(p)}: '{title}' on {s.astimezone(cfg.tz):%A %d %B %Y %H:%M} to "
            f"{e.astimezone(cfg.tz):%H:%M} {getattr(cfg.tz, 'key', '')}. "
            f"Import it into any calendar app.{warn}"
        )

    return [
        Tool(
            "create_calendar_event",
            "Create a calendar event as an .ics file the user can import. Times are ISO 8601; "
            f"without an offset they are read as {tz_name}.",
            {
                "title": Param(str, True, "event title"),
                "start": Param(str, True, "e.g. 2026-12-20T15:00"),
                "end": Param(str, False, "default start + 1 hour"),
                "description": Param(str, False, "details"),
                "location": Param(str, False, "place or link"),
            },
            create_calendar_event,
            mutates=True,
        ),
    ]

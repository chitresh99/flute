"""The agent's single source of 'now'. Injected so tests can freeze time."""

from __future__ import annotations

from datetime import datetime, timezone, tzinfo


class Clock:
    def __init__(self, tz: tzinfo, fixed: datetime | None = None) -> None:
        self.tz = tz
        self._fixed = fixed

    def now(self) -> datetime:
        return (self._fixed or datetime.now(timezone.utc)).astimezone(self.tz)

    def describe(self) -> str:
        n = self.now()
        off = n.strftime("%z")
        off = f"UTC{off[:3]}:{off[3:]}" if off else "UTC"
        return f"{n:%A, %d %B %Y, %H:%M} ({getattr(self.tz, 'key', str(self.tz))}, {off}); ISO {n.isoformat(timespec='seconds')}"

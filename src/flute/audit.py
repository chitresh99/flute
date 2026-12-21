"""Append-only JSONL log of every model call, tool call and approval, redacted."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flute.security import Redactor


class Audit:
    def __init__(self, path: Path, redactor: Redactor) -> None:
        self.path = path
        self.redactor = redactor
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = ""

    def log(self, event: str, **data: Any) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "run": self.run_id, "event": event, **data}
        rec = self.redactor.redact_obj(rec)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

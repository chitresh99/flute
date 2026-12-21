"""Test doubles: a scripted model and a silent UI. No network, no keys."""

from __future__ import annotations

import contextlib
from datetime import datetime, timezone
from typing import Any, Callable, ContextManager
from zoneinfo import ZoneInfo

import pytest

from flute.agent import Agent, Plan, Step
from flute.clock import Clock
from flute.config import Config
from flute.errors import LLMError
from flute.llm import LLMReply
from flute.runtime import build_runtime

TZ = ZoneInfo("Asia/Kolkata")
FIXED_NOW = datetime(2026, 12, 18, 11, 52, tzinfo=timezone.utc)  # 17:22 IST
INTERRUPT = "<<ctrl-c>>"  # put in a FakeLLM script to simulate Ctrl+C at that call


class FakeLLM:
    """Replays scripted replies so the whole control flow is deterministic."""

    def __init__(self, script: list[str]) -> None:
        self.script = list(script)
        self.calls = self.prompt_tokens = self.completion_tokens = 0
        self.seen: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]]) -> LLMReply:
        self.calls += 1
        self.seen.append(messages)
        if not self.script:
            raise LLMError("script exhausted")
        if self.script[0] == INTERRUPT:
            self.script.pop(0)
            raise KeyboardInterrupt
        return LLMReply(content=self.script.pop(0), reasoning_details=[{"type": "reasoning.text", "text": "x"}])


class SilentUI:
    def __init__(self, approve: bool = False) -> None:
        self.approve = approve
        self.events: list[str] = []

    def busy(self, label: str) -> ContextManager[Any]:
        return contextlib.nullcontext()

    def on_plan(self, plan: Plan, replanned: bool = False) -> None:
        self.events.append("replan" if replanned else "plan")

    def on_step_start(self, step: Step, total: int) -> None:
        self.events.append(f"start{step.id}")

    def on_tool_call(self, name: str, args: dict[str, Any], thought: str) -> None:
        self.events.append(f"call:{name}")

    def on_tool_result(self, name: str, result: str, ok: bool) -> None:
        self.events.append(f"result:{name}:{ok}")

    def on_step_done(self, step: Step) -> None:
        self.events.append(f"done{step.id}:{step.status}")

    def confirm(self, name: str, args: dict[str, Any]) -> bool:
        self.events.append(f"confirm:{name}")
        return self.approve

    def warn(self, msg: str) -> None:
        self.events.append(f"warn:{msg}")


MakeAgent = Callable[..., tuple[Agent, SilentUI, FakeLLM]]


@pytest.fixture
def make_agent(tmp_path) -> MakeAgent:
    counter = iter(range(1000))

    def _make(script: list[str] | None = None, approve: bool = False, **cfg_overrides: Any):
        cfg = Config(openrouter_api_key="sk-or-v1-" + "a" * 40, tz=TZ,
                     workspace=tmp_path / f"ws{next(counter)}", **cfg_overrides)
        ui, llm = SilentUI(approve), FakeLLM(script or [])
        agent, _, _ = build_runtime(cfg, ui, llm=llm, clock=Clock(TZ, FIXED_NOW))
        return agent, ui, llm

    return _make

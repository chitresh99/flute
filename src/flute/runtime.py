"""Wires config, security, tools, model and UI into a ready Agent. Tests inject fakes here."""

from __future__ import annotations

from flute.agent import UI, Agent
from flute.audit import Audit
from flute.clock import Clock
from flute.config import Config
from flute.llm import LLM, OpenRouterLLM
from flute.security import Redactor, Sandbox
from flute.tools import ToolContext


def build_runtime(cfg: Config, ui: UI, llm: LLM | None = None,
                  clock: Clock | None = None) -> tuple[Agent, ToolContext, Audit]:
    redactor = Redactor(cfg.secret_values())
    sandbox = Sandbox(cfg.workspace)
    ctx = ToolContext(cfg=cfg, clock=clock or Clock(cfg.tz), redactor=redactor, sandbox=sandbox)
    audit = Audit(sandbox.root / ".flute" / "audit.jsonl", redactor)
    if llm is None:
        llm = OpenRouterLLM(cfg)
        llm.on_retry = ui.warn
    agent = Agent(cfg, llm, ctx, ui, audit)
    return agent, ctx, audit

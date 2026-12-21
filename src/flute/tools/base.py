"""Tool registry primitives and the shared context every tool receives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from flute.clock import Clock
from flute.config import Config
from flute.errors import ToolError
from flute.security import Redactor, Sandbox


@dataclass
class Param:
    type: type
    required: bool
    desc: str


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, Param]
    fn: Callable[..., str]
    side_effect: bool = False   # leaves the machine: needs human approval
    mutates: bool = False       # changes state: only allowed in steps that declare it
    precheck: Callable[..., None] | None = None  # guardrails to run BEFORE asking for approval
    available: bool = True
    unavailable_reason: str = ""

    def validate(self, args: dict[str, Any]) -> dict[str, Any]:
        unknown = set(args) - set(self.params)
        if unknown:
            raise ToolError(f"Unknown argument(s) for {self.name}: {sorted(unknown)}")
        clean: dict[str, Any] = {}
        for name, p in self.params.items():
            if name not in args or args[name] is None:
                if p.required:
                    raise ToolError(f"Missing required argument {name!r} for {self.name}")
                continue
            v = args[name]
            if p.type is int and isinstance(v, str) and v.strip().lstrip("-").isdigit():
                v = int(v)
            if p.type is bool and isinstance(v, str):
                v = v.strip().lower() in {"true", "1", "yes"}
            if (p.type is int and isinstance(v, bool)) or not isinstance(v, p.type):
                raise ToolError(f"Argument {name!r} for {self.name} must be {p.type.__name__}")
            clean[name] = v
        return clean

    def signature(self) -> str:
        ps = ", ".join(f"{n}: {p.type.__name__}{'' if p.required else ' (optional)'}" for n, p in self.params.items())
        flag = "  [needs user approval]" if self.side_effect else ""
        flag += "  [changes state]" if self.mutates else ""
        lines = [f"- {self.name}({ps}){flag}: {self.description}"]
        lines += [f"    {n}: {p.desc}" for n, p in self.params.items()]
        return "\n".join(lines)


@dataclass
class ToolContext:
    cfg: Config
    clock: Clock
    redactor: Redactor
    sandbox: Sandbox
    sources: dict[str, str] = field(default_factory=dict)   # url -> title, for citations
    artifacts: list[str] = field(default_factory=list)       # files the run produced
    searches: list[str] = field(default_factory=list)        # queries already run this task
    _exa: Any = None

    def add_artifact(self, path: str) -> None:
        if path not in self.artifacts:
            self.artifacts.append(path)

    def exa(self) -> Any:
        if self._exa is None:
            from exa_py import Exa
            self._exa = Exa(api_key=self.cfg.exa_api_key)
        return self._exa

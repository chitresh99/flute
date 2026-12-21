"""Colourful terminal UI built on rich. Implements the agent's UI protocol."""

from __future__ import annotations

import json
from typing import Any, ContextManager

from flute import __version__
from flute.agent import Plan, RunResult, Step
from flute.clock import Clock
from flute.config import Config
from flute.llm import LLM
from flute.security import truncate
from flute.tools import Tool

LOGO = r"""
    ______      __
   / __/ /_  __/ /____
  / /_/ / / / / __/ _ \
 / __/ / /_/ / /_/  __/
/_/ /_/\__,_/\__/\___/
"""
GRADIENT = ["#ff5f87", "#ff8700", "#ffd700", "#5fff87", "#5fd7ff", "#af87ff"]
STATUS = {"pending": ("○", "grey50"), "running": ("◐", "bold yellow"),
          "done": ("●", "bold green"), "failed": ("✗", "bold red"), "skipped": ("–", "grey42")}

HELP = """[bold]commands[/]
  [cyan]/help[/]    this help
  [cyan]/tools[/]   show tools and which are enabled
  [cyan]/time[/]    current time as the agent sees it
  [cyan]/files[/]   list workspace files
  [cyan]/log[/]     path of the audit log
  [cyan]/quit[/]    exit
Anything else is treated as a task. Ctrl+C cancels a running task."""


class RichUI:
    def __init__(self) -> None:
        from rich.console import Console
        self.console = Console(highlight=False)

    # ---- UI protocol ---------------------------------------------------------

    def busy(self, label: str) -> ContextManager[Any]:
        return self.console.status(f"[bold magenta]{label}[/]", spinner="dots12", spinner_style="magenta")

    def on_plan(self, plan: Plan, replanned: bool = False) -> None:
        from rich.panel import Panel
        from rich.table import Table
        t = Table.grid(padding=(0, 1))
        t.add_column(width=2)
        t.add_column(style="bold cyan", width=3)
        t.add_column()
        for s in plan.steps:
            icon, style = STATUS[s.status]
            t.add_row(f"[{style}]{icon}[/]", f"{s.id}.", f"[white]{s.title}[/]  [grey50]{s.done_when}[/]")
        title = "[bold yellow]revised roadmap[/]" if replanned else "[bold magenta]roadmap[/]"
        self.console.print(Panel(t, title=title, subtitle=f"[grey70]{plan.goal}[/]",
                                 border_style="yellow" if replanned else "magenta", padding=(1, 2)))

    def on_step_start(self, step: Step, total: int) -> None:
        self.console.rule(f"[bold cyan]step {step.id}/{total}[/] [white]{step.title}[/]", style="cyan", align="left")

    def on_tool_call(self, name: str, args: dict[str, Any], thought: str) -> None:
        if thought:
            self.console.print(f"  [italic grey62]{thought}[/]")
        shown = ", ".join(f"{k}={truncate(json.dumps(v, ensure_ascii=False), 70)}" for k, v in args.items())
        self.console.print(f"  [bold #5fd7ff]→ {name}[/][grey70]({shown})[/]")

    def on_tool_result(self, name: str, result: str, ok: bool) -> None:
        first = " ".join(result.split())[:160]
        color = "green" if ok else "red"
        self.console.print(f"    [{color}]{'ok' if ok else 'err'}[/] [grey58]{first}[/]")

    def on_step_done(self, step: Step) -> None:
        icon, style = STATUS[step.status]
        self.console.print(f"  [{style}]{icon} {step.status}[/] [grey74]{truncate(step.result, 300)}[/]\n")

    def confirm(self, name: str, args: dict[str, Any]) -> bool:
        from rich.panel import Panel
        from rich.prompt import Confirm
        body = "\n".join(f"[bold]{k}[/]: {v}" for k, v in args.items())
        self.console.print(Panel(body, title=f"[bold yellow]approval needed: {name}[/]",
                                 subtitle="[grey70]this leaves your machine[/]", border_style="yellow"))
        return Confirm.ask("[bold yellow]Allow this action?[/]", default=False, console=self.console)

    def warn(self, msg: str) -> None:
        self.console.print(f"[bold yellow]![/] {msg}")

    # ---- screens -------------------------------------------------------------

    def banner(self, cfg: Config, tools: dict[str, Tool], clock: Clock) -> None:
        from rich.text import Text
        for i, line in enumerate(LOGO.strip("\n").splitlines()):
            self.console.print(Text(line, style=f"bold {GRADIENT[i % len(GRADIENT)]}"))
        self.console.print(f"[grey70]v{__version__} · plan, act, verify[/]\n")
        self.console.print(f"[bold]model[/]  [cyan]{cfg.model}[/]{'  [grey58]+reasoning[/]' if cfg.reasoning else ''}")
        self.console.print(f"[bold]time[/]   [cyan]{clock.describe()}[/]")
        self.console.print(f"[bold]files[/]  [cyan]{cfg.workspace}[/]")
        parts = [f"[green]{t.name}[/]" if t.available else f"[grey42 strike]{t.name}[/]" for t in tools.values()]
        self.console.print("[bold]tools[/]  " + " ".join(parts))
        self.console.print("[grey58]type a task, or /help[/]\n")

    def tools_table(self, tools: dict[str, Tool]) -> None:
        for t in tools.values():
            state = "[green]on[/]" if t.available else f"[red]off[/] [grey58]({t.unavailable_reason})[/]"
            appr = " [yellow]approval[/]" if t.side_effect else ""
            self.console.print(f"  {state} [bold]{t.name}[/]{appr} [grey70]{t.description}[/]")

    def answer(self, res: RunResult, llm: LLM) -> None:
        from rich.markdown import Markdown
        from rich.panel import Panel
        title, color = ("[bold yellow]partial answer[/]", "yellow") if res.stopped else ("[bold green]answer[/]", "green")
        self.console.print(Panel(Markdown(res.answer), title=title, border_style=color, padding=(1, 2)))
        done = sum(s.status == "done" for s in res.plan.steps)
        self.console.print(f"[grey58]{done}/{len(res.plan.steps)} steps · {res.seconds:.1f}s · "
                           f"{res.calls} model calls · {res.tokens} tokens"
                           f"{' · files: ' + ', '.join(res.artifacts) if res.artifacts else ''}[/]\n")

"""Entry point: `uv run flute` (interactive) or `uv run flute "task"` (one-shot)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from flute import APP
from flute.config import Config
from flute.errors import ConfigError, FluteError
from flute.runtime import build_runtime
from flute.tui import HELP, RichUI


def repl(cfg: Config, one_shot: str | None) -> int:
    ui = RichUI()
    try:
        agent, ctx, audit = build_runtime(cfg, ui)
    except ConfigError as e:
        ui.console.print(f"[bold red]config error:[/] {e}")
        return 2

    def run_task(task: str) -> None:
        try:
            ui.answer(agent.run(task), agent.llm)
        except KeyboardInterrupt:
            ui.warn("cancelled")
        except FluteError as e:
            ui.console.print(f"[bold red]error:[/] {e}")

    if one_shot:
        run_task(one_shot)
        return 0

    ui.banner(cfg, agent.tools, ctx.clock)
    while True:
        try:
            line = ui.console.input("[bold #ff5f87]flute[/] [bold #af87ff]›[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            ui.console.print("\n[grey58]bye[/]")
            return 0
        if not line:
            continue
        cmd = line.lower()
        if cmd in {"/quit", "/exit", "/q"}:
            ui.console.print("[grey58]bye[/]")
            return 0
        if cmd == "/help":
            ui.console.print(HELP)
        elif cmd == "/tools":
            ui.tools_table(agent.tools)
        elif cmd == "/time":
            ui.console.print(f"  [cyan]{ctx.clock.describe()}[/]")
        elif cmd == "/files":
            ui.console.print(agent.tools["list_files"].fn())
        elif cmd == "/log":
            ui.console.print(f"  [cyan]{audit.path}[/]")
        elif cmd.startswith("/"):
            ui.warn(f"unknown command {line}; try /help")
        else:
            run_task(line)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=APP, description="flute: a plan-and-execute AI agent")
    ap.add_argument("task", nargs="*", help="run one task and exit")
    ap.add_argument("--workspace", type=Path, help="where files, calendar events and logs are written")
    ap.add_argument("--check", action="store_true",
                    help="test keys, email login and Notion without sending anything or calling a model")
    args = ap.parse_args(argv)

    try:
        from dotenv import find_dotenv, load_dotenv
        # Search upward from the current folder, so running from a subdirectory still works.
        # override=True: values in .env win over stale or empty variables in the shell.
        env_path = find_dotenv(usecwd=True)
        if env_path:
            load_dotenv(env_path, override=True)
            # Anchor the default workspace next to .env, not wherever the command was run.
            os.environ.setdefault("FLUTE_WORKSPACE", str(Path(env_path).parent / "flute_workspace"))
        cfg = Config.from_env(args.workspace)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if args.check:
        return check(cfg)
    return repl(cfg, " ".join(args.task) if args.task else None)


def check(cfg: Config) -> int:
    from flute.doctor import run_checks
    ui = RichUI()
    with ui.console.status("[magenta]checking[/]"):
        results = run_checks(cfg)
    for c in results:
        mark = {True: "[green]ok  [/]", False: "[red]fail[/]", None: "[grey50]off [/]"}[c.ok]
        ui.console.print(f"  {mark} [bold]{c.name}[/]  [grey70]{c.detail}[/]")
    return 1 if any(c.ok is False for c in results) else 0

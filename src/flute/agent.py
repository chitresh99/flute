"""The agent loop: plan, execute each step in a bounded loop, replan on failure, synthesize."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, ContextManager, Protocol

from flute import APP, prompts
from flute.audit import Audit
from flute.config import Config
from flute.errors import BudgetExceeded, LLMError, SecurityError, ToolError, ToolUnavailable
from flute.llm import LLM, LLMReply, assistant_message
from flute.protocol import ask_json
from flute.security import truncate, wrap_untrusted
from flute.tools import ToolContext, build_tools


@dataclass
class Step:
    id: int
    title: str
    instructions: str
    done_when: str = ""
    tools: list[str] = field(default_factory=list)  # state-changing tools this step may use
    status: str = "pending"  # pending | running | done | failed | skipped
    result: str = ""
    terminal: bool = False   # failed for a reason retrying cannot fix (guardrail or user decline)


@dataclass
class Plan:
    goal: str
    steps: list[Step]


@dataclass
class RunResult:
    answer: str
    plan: Plan
    sources: dict[str, str]
    artifacts: list[str]
    seconds: float
    calls: int = 0       # model requests this run, including retries
    tokens: int = 0
    stopped: str = ""    # why the run ended early, if it did


class UI(Protocol):
    """Everything the agent needs from a front end. The TUI and the tests both implement it."""

    def busy(self, label: str) -> ContextManager[Any]: ...
    def on_plan(self, plan: Plan, replanned: bool = False) -> None: ...
    def on_step_start(self, step: Step, total: int) -> None: ...
    def on_tool_call(self, name: str, args: dict[str, Any], thought: str) -> None: ...
    def on_tool_result(self, name: str, result: str, ok: bool) -> None: ...
    def on_step_done(self, step: Step) -> None: ...
    def confirm(self, name: str, args: dict[str, Any]) -> bool: ...
    def warn(self, msg: str) -> None: ...


class Agent:
    def __init__(self, cfg: Config, llm: LLM, ctx: ToolContext, ui: UI, audit: Audit) -> None:
        self.cfg, self.llm, self.ctx, self.ui, self.audit = cfg, llm, ctx, ui, audit
        self.tools = build_tools(ctx)
        self._refused: dict[str, str] = {}  # tool -> why it must not run again this task (declined, unavailable)
        self._last_kind = "ok"              # ok | error | blocked | declined | unavailable
        self._t0 = time.monotonic()
        self._calls0 = 0

    # ---- helpers -------------------------------------------------------------

    def _tool_docs(self) -> str:
        return "\n".join(t.signature() for t in self.tools.values() if t.available)

    def _unavailable_docs(self) -> str:
        off = [f"- {t.name} (unavailable: {t.unavailable_reason})" for t in self.tools.values() if not t.available]
        return ("Unavailable capabilities:\n" + "\n".join(off) + "\n") if off else ""

    def _planner_prompt(self) -> str:
        return prompts.PLANNER.format(app=APP, now=self.ctx.clock.describe(), tools=self._tool_docs(),
                                      unavailable=self._unavailable_docs(), max_steps=self.cfg.max_steps)

    def _chat_json(self, label: str, messages: list[dict[str, Any]],
                   validate: Callable[[dict[str, Any]], dict[str, Any]]) -> tuple[dict[str, Any], LLMReply]:
        self._check_budget()
        with self.ui.busy(self._progress(label)):
            obj, reply = ask_json(self.llm, messages, validate)
        self.audit.log("llm", label=label, reply=reply.content[:2000])
        return obj, reply

    # ---- budget --------------------------------------------------------------

    def _used(self) -> tuple[float, int]:
        return time.monotonic() - self._t0, self.llm.calls - self._calls0

    def _progress(self, label: str) -> str:
        secs, calls = self._used()
        return f"{label} · {secs:.0f}s / {self.cfg.max_run_seconds}s · {calls}/{self.cfg.max_run_calls} calls"

    def _check_budget(self) -> None:
        """Per-step limits do not bound a whole run. This does."""
        secs, calls = self._used()
        if secs >= self.cfg.max_run_seconds:
            raise BudgetExceeded(f"time budget of {self.cfg.max_run_seconds}s used up")
        if calls >= self.cfg.max_run_calls:
            raise BudgetExceeded(f"budget of {self.cfg.max_run_calls} model calls used up")

    # ---- planning ------------------------------------------------------------

    def _validate_plan(self, obj: dict[str, Any]) -> dict[str, Any]:
        steps = obj.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError("'steps' must be a non-empty list")
        mutating = {n for n, t in self.tools.items() if t.mutates and t.available}
        for s in steps:
            if not isinstance(s, dict) or not isinstance(s.get("title"), str) or not isinstance(s.get("instructions"), str):
                raise ValueError("each step needs string 'title' and 'instructions'")
            tools = s.setdefault("tools", [])
            if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
                raise ValueError("each step's 'tools' must be a list of tool names")
            # Read-only tools are always allowed, so drop them; reject anything unknown.
            s["tools"] = [t for t in tools if t in mutating]
            bad = [t for t in tools if t not in self.tools or (t not in mutating and not self.tools[t].available)]
            if bad:
                raise ValueError(f"unknown or unavailable tools {bad}; state-changing tools are {sorted(mutating)}")
        obj["steps"] = steps[: self.cfg.max_steps]
        return obj

    @staticmethod
    def _to_steps(raw: list[dict[str, Any]], start_id: int) -> list[Step]:
        return [Step(id=start_id + i, title=s["title"].strip(), instructions=s["instructions"].strip(),
                     done_when=str(s.get("done_when", "")).strip(), tools=list(s.get("tools", [])))
                for i, s in enumerate(raw)]

    def make_plan(self, task: str) -> Plan:
        obj, _ = self._chat_json("planning", [{"role": "system", "content": self._planner_prompt()},
                                              {"role": "user", "content": task}], self._validate_plan)
        plan = Plan(goal=str(obj.get("goal") or task), steps=self._to_steps(obj["steps"], 1))
        self.audit.log("plan", goal=plan.goal, steps=[s.title for s in plan.steps])
        return plan

    def replan(self, task: str, plan: Plan, failed: Step) -> list[Step]:
        done = "\n".join(f"{s.id}. [{s.status}] {s.title}: {s.result}"
                         for s in plan.steps if s.status in {"done", "failed"})
        user = (f"Original task: {task}\n\nProgress so far:\n{done}\n\n"
                f"Step {failed.id} failed. Plan ONLY the remaining steps needed to still reach the goal, "
                "using a different approach than the one that failed. Keep every target the user named "
                "(file, recipient, person, date, place). Never switch to a different one: if a named input "
                "does not exist, the goal is unreachable. If the goal is unreachable, return one step that "
                "reports why, with \"tools\": [].")
        obj, _ = self._chat_json("replanning", [{"role": "system", "content": self._planner_prompt()},
                                                {"role": "user", "content": user}], self._validate_plan)
        return self._to_steps(obj["steps"], failed.id + 1)

    # ---- execution -----------------------------------------------------------

    def _validate_action(self, obj: dict[str, Any]) -> dict[str, Any]:
        action = obj.get("action")
        if not isinstance(action, str):
            raise ValueError("'action' must be a string")
        if action != "finish_step" and (action not in self.tools or not self.tools[action].available):
            raise ValueError(f"unknown or unavailable action {action!r}")
        args = obj.get("args", {})
        if not isinstance(args, dict):
            raise ValueError("'args' must be an object")
        obj["args"] = args
        return obj

    def run_tool(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """Run one tool. Sets self._last_kind so the caller can tell a fixable error
        from one that retrying or replanning must not try to get around."""
        tool = self.tools[name]
        self._last_kind = "error"
        if name in self._refused:
            # A "no" or a dead connection covers the whole run. Without this the replanner
            # asked for approval again, three times, for an email that could not be sent.
            self._last_kind = self._refused[name].split(":", 1)[0]
            return (f"ERROR: {name} cannot be used again in this task ({self._refused[name]}). "
                    "Do not retry. Finish the step and report it."), False
        try:
            clean = tool.validate(args)
            if tool.side_effect:
                if tool.precheck:
                    tool.precheck(**clean)  # never ask the user to approve something a guardrail will refuse
                approved = self.ui.confirm(name, self.ctx.redactor.redact_obj(clean))
                self.audit.log("approval", tool=name, approved=approved, args=clean)
                if not approved:
                    self._refused[name] = "declined: the user said no"
                    self._last_kind = "declined"
                    return ("The user DECLINED this action. Do not retry it; "
                            "finish the step and report that it was declined."), False
            out = tool.fn(**clean)
            ok = True
            self._last_kind = "ok"
        except SecurityError as e:
            out, ok = f"ERROR: {e}", False
            self._last_kind = "blocked"
        except ToolUnavailable as e:
            out, ok = f"ERROR: {e}", False
            self._refused[name] = f"unavailable: {e}"
            self._last_kind = "unavailable"
        except ToolError as e:
            out, ok = f"ERROR: {e}", False
        except Exception as e:  # noqa: BLE001  a buggy tool must not crash the run
            out, ok = f"ERROR: unexpected {type(e).__name__}: {e}", False
        out = truncate(self.ctx.redactor.redact(out), self.cfg.tool_output_chars)
        self.audit.log("tool", tool=name, args=args, ok=ok, output=out[:1500])
        return out, ok

    def execute_step(self, task: str, plan: Plan, step: Step) -> None:
        prior = "\n".join(f"Step {s.id} ({s.status}) {s.title}: {s.result}"
                          for s in plan.steps if s.status in {"done", "failed"}) or "(none yet)"
        def mark(s: Step) -> str:
            return "  <- CURRENT" if s is step else ("  (done)" if s.status in {"done", "failed"} else "  (later, not yours)")
        roadmap = "\n".join(f"{s.id}. {s.title}{mark(s)}" for s in plan.steps)
        allowed = ", ".join(step.tools) or "none (this step only reads and reports)"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": prompts.EXECUTOR.format(app=APP, now=self.ctx.clock.describe(),
                                                                  tools=self._tool_docs())},
            {"role": "user", "content": f"User task: {task}\nGoal: {plan.goal}\n\nRoadmap:\n{roadmap}\n\n"
                                        f"Results of earlier steps:\n{prior}\n\n"
                                        f"CURRENT STEP {step.id}: {step.title}\nInstructions: {step.instructions}\n"
                                        f"Done when: {step.done_when or 'the instructions are satisfied'}\n"
                                        f"State-changing tools allowed in this step: {allowed}"},
        ]
        seen: dict[str, int] = {}
        for it in range(self.cfg.max_iters_per_step):
            if it == self.cfg.max_iters_per_step - 1:
                messages.append({"role": "user", "content": "Action budget exhausted. Call finish_step now with "
                                                            "what you have; set success=false if incomplete."})
            obj, reply = self._chat_json(f"step {step.id} · thinking", messages, self._validate_action)
            messages.append(assistant_message(reply))
            action, args, thought = obj["action"], obj["args"], str(obj.get("thought", ""))

            if action == "finish_step":
                step.result = str(args.get("result", "")).strip() or "(no result given)"
                success = args.get("success", True)
                step.status = "done" if success is True or str(success).lower() == "true" else "failed"
                return

            key = json.dumps([action, args], sort_keys=True)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > 1:
                # Loop detection: the cheapest fix for the most common agent failure.
                messages.append({"role": "user", "content": f"You already called {action} with these exact args. "
                                                            "Use the earlier result or try something different."})
                continue

            self.ui.on_tool_call(action, self.ctx.redactor.redact_obj(args), thought)
            if self.tools[action].mutates and action not in step.tools:
                # Enforced in code, not just asked for in the prompt: a step may only change
                # the world in the ways the plan declared for it.
                out, ok = (f"ERROR: {action} is not allowed in this step (allowed: {allowed}). "
                           "Another step is responsible for it. Finish this step instead."), False
                self.audit.log("blocked", step=step.id, tool=action, args=args)
            else:
                out, ok = self.run_tool(action, args)
                if self._last_kind in {"blocked", "declined", "unavailable"}:
                    step.terminal = True
            self.ui.on_tool_result(action, out, ok)
            messages.append({"role": "user", "content": wrap_untrusted(action, out)})

        step.status = "failed"
        step.result = step.result or "Step ran out of its action budget without finishing."

    # ---- synthesis -----------------------------------------------------------

    def _artifact_contents(self, limit: int = 1500) -> str:
        """Show the writer what is actually on disk, so it cannot report something the files contradict."""
        parts = []
        for rel in self.ctx.artifacts:
            p = self.ctx.sandbox.root / rel
            if p.suffix == ".ics" or not p.is_file():
                parts.append(f"- {rel}")
                continue
            body = truncate(self.ctx.redactor.redact(p.read_text(encoding="utf-8", errors="replace")), limit)
            parts.append(f"- {rel}:\n<file_content>\n{body}\n</file_content>")
        return "\n".join(parts)

    def synthesize(self, task: str, plan: Plan) -> str:
        results = "\n\n".join(f"Step {s.id} [{s.status}] {s.title}\n{s.result}" for s in plan.steps)
        sources = "\n".join(f"- {t}: {u}" for u, t in self.ctx.sources.items()) or "(none)"
        files = self._artifact_contents() or "(none)"
        msgs = [{"role": "system", "content": prompts.WRITER.format(app=APP, now=self.ctx.clock.describe())},
                {"role": "user", "content": f"Task: {task}\n\nStep results:\n{results}\n\n"
                                            f"Source URLs:\n{sources}\n\nFiles created (actual contents on disk):\n{files}"}]
        try:
            with self.ui.busy(self._progress("writing answer")):
                reply = self.llm.chat(msgs)
        except LLMError as e:
            self.ui.warn(f"Could not write the answer with the model ({e}); showing raw results.")
            return self.fallback_answer(plan, "")
        self.audit.log("answer", text=reply.content[:4000])
        return self.ctx.redactor.redact(reply.content)

    def fallback_answer(self, plan: Plan | None, stopped: str) -> str:
        """Built without the model, so it works when the model is the problem or the user is waiting."""
        lines = [f"**Stopped early: {stopped}.** Here is what was done." if stopped else "Results:"]
        if plan is None:
            lines.append("\nNo plan was made yet.")
        else:
            for s in plan.steps:
                lines.append(f"\n- **{s.id}. {s.title}** ({s.status})" + (f": {s.result}" if s.result else ""))
        if self.ctx.artifacts:
            lines.append("\nFiles: " + ", ".join(self.ctx.artifacts))
        if self.ctx.sources:
            lines.append("\nSources:\n" + "\n".join(f"- [{t}]({u})" for u, t in self.ctx.sources.items()))
        return self.ctx.redactor.redact("\n".join(lines))

    # ---- main loop -----------------------------------------------------------

    def run(self, task: str) -> RunResult:
        t0 = time.monotonic()
        self.audit.run_id = uuid.uuid4().hex[:8]
        self.ctx.sources.clear()
        self.ctx.artifacts.clear()
        self.ctx.searches.clear()
        self._refused.clear()
        calls0, tokens0 = self.llm.calls, self.llm.prompt_tokens + self.llm.completion_tokens
        self._t0, self._calls0 = t0, calls0
        self.audit.log("task", task=task)

        plan: Plan | None = None
        stopped = ""
        try:
            plan = self.make_plan(task)
            self.ui.on_plan(plan)
            self._execute_plan(task, plan)
        except BudgetExceeded as e:
            stopped = str(e)
        except KeyboardInterrupt:
            stopped = "cancelled with Ctrl+C"
        if stopped:
            self.ui.warn(f"Stopped: {stopped}")
            self.audit.log("stop", reason=stopped)
            if plan:
                for s in plan.steps:
                    if s.status == "running":
                        s.status, s.result = "failed", s.result or f"interrupted ({stopped})"
                    elif s.status == "pending":
                        s.status = "skipped"
            answer = self.fallback_answer(plan, stopped)
        else:
            assert plan is not None
            answer = self.synthesize(task, plan)
        return RunResult(answer, plan or Plan(goal=task, steps=[]), dict(self.ctx.sources),
                         list(self.ctx.artifacts), time.monotonic() - t0,
                         calls=self.llm.calls - calls0,
                         tokens=self.llm.prompt_tokens + self.llm.completion_tokens - tokens0,
                         stopped=stopped)

    def _execute_plan(self, task: str, plan: Plan) -> None:
        replans, i = 0, 0
        while i < len(plan.steps):
            step = plan.steps[i]
            step.status = "running"
            self.ui.on_step_start(step, len(plan.steps))
            try:
                self.execute_step(task, plan, step)
            except LLMError as e:
                step.status, step.result = "failed", f"Model error: {e}"
            self.ui.on_step_done(step)
            self.audit.log("step", id=step.id, status=step.status, result=step.result)

            if step.status == "failed" and step.terminal:
                # A guardrail or a user "no" is an answer, not an obstacle to route around.
                for later in plan.steps[i + 1:]:
                    later.status = "skipped"
                self.audit.log("stop", step=step.id, reason="terminal failure")
                break
            if step.status == "failed" and replans < self.cfg.max_replans and i + 1 <= self.cfg.max_steps:
                replans += 1
                try:
                    new_steps = self.replan(task, plan, step)
                    plan.steps = plan.steps[: i + 1] + new_steps[: max(1, self.cfg.max_steps - i - 1)]
                    self.ui.on_plan(plan, replanned=True)
                except LLMError as e:
                    self.ui.warn(f"Replanning failed: {e}")
            i += 1

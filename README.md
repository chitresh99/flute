# flute

A plan-and-execute AI agent in Python. You give it a task. It plans a short roadmap, works each step with tools, replans when a step fails, and writes a final answer from what actually happened. It runs in a colourful terminal UI.

The goal of the project is to learn the engineering behind agents: control flow, failure handling, guardrails, and the tradeoffs between them. Breadth is not the goal. It should do a few things accurately.

## Run

```
cp .env.example .env      # fill in OPENROUTER_API_KEY and EXA_API_KEY
uv sync
uv run flute              # interactive TUI
uv run flute "find the next SpaceX launch date and add it to my calendar"
uv run pytest             # offline tests, no keys or network
```

## Layout

```
src/flute/
  __init__.py        version and app name
  __main__.py        python -m flute
  cli.py             argument parsing, .env loading, REPL loop
  config.py          Config dataclass read from the environment
  errors.py          exception hierarchy
  security.py        Redactor, Sandbox, URL guard, untrusted-output wrapper
  audit.py           JSONL audit log
  clock.py           single source of "now"
  llm.py             OpenRouter client with retry policy
  protocol.py        JSON extraction, validation and repair
  prompts.py         planner, executor and writer prompts
  agent.py           plan, execute, replan, synthesize
  runtime.py         wires everything into an Agent; tests inject fakes here
  tui.py             rich terminal UI
  tools/
    __init__.py      registry (build_tools)
    base.py          Param, Tool, ToolContext
    basics.py        get_time, calculate
    web.py           web_search, read_url (Exa)
    files.py         write_file, read_file, list_files
    calendar_ics.py  create_calendar_event
    mail.py          send_email
    notion.py        notion_search, notion_create_page
tests/
  conftest.py        FakeLLM, SilentUI, make_agent fixture
  test_protocol.py, test_security.py, test_tools.py, test_agent.py
```

Adding an integration means writing one module in `tools/` with a `tools(ctx)` function and adding it to `MODULES` in `tools/__init__.py`.

## What it can do

| Tool | Needs | Approval |
|---|---|---|
| get_time, calculate | nothing | no |
| web_search, read_url | EXA_API_KEY | no |
| write_file, read_file, list_files | nothing (workspace only) | no |
| create_calendar_event (.ics file) | nothing | no |
| send_email (one recipient, optional attachment) | SMTP settings | yes |
| notion_search | NOTION_TOKEN | no |
| notion_create_page | NOTION_TOKEN | yes |

TUI commands: `/help`, `/tools`, `/time`, `/files`, `/log`, `/quit`. Ctrl+C cancels a running task.

## Architecture

Dependencies point one way: `errors` and `config` at the bottom, then `security`, `clock`, `audit`, `llm`, `protocol`, then `tools`, then `agent`, then `runtime`, `tui` and `cli` at the top. Nothing lower imports anything higher.

- **Config**: everything comes from `.env`, is validated once, and lives in a frozen dataclass.
- **Clock**: the only source of "now". It is injected, so tests freeze time.
- **LLM**: OpenRouter through the OpenAI SDK, with flute's own retry policy.
- **Protocol**: extract, validate, and repair the model's JSON.
- **Tools**: a typed registry. Tools declare their parameters, whether they have side effects, and whether they are available.
- **Agent**: talks to the front end only through the `UI` protocol, so the tests swap in a silent UI and a scripted fake model.

### The run loop

- **Planner**: one call. It sees the current time, the available tools, and the unavailable ones with the reason. It returns 1 to N steps, each with a `done_when` criterion.
- **Executor**: for each step, a fresh conversation. It gets the goal, the roadmap, short results from earlier steps, and the current step. It loops: think, pick one action, run the tool, observe. It stops when it calls `finish_step`.
- **Replanner**: when a step fails, it plans only the remaining steps and is told to use a different approach. It runs at most `FLUTE_MAX_REPLANS` times.
- **Writer**: one call that turns the step results into the answer. It may only cite URLs that tools actually returned, and it must not claim actions that no step confirms.

## Safeguards

| Risk | Defense |
|---|---|
| Prompt injection from web pages or files | Tool output is wrapped in `<tool_output>` tags and marked untrusted. The wrapper cannot be closed early. Every side effect still needs human approval, which is the real backstop. |
| Leaking keys | All tool output is redacted before the model sees it. Outbound payloads (search queries, URLs, email, Notion) are hard blocked, not silently redacted, if they contain a secret. This is checked even after the user approves. |
| File system escape | All file access is confined to the workspace. Traversal, absolute paths, symlinks out, `.env*` and the audit directory are blocked. |
| SSRF | read_url only accepts public http(s) hosts. |
| Wrong recipient | Single recipient per email, address validation, and an optional allowlist. |
| A step doing another step's work | The plan declares which state-changing tools each step may use. The executor enforces it in code; a write in an info-only step is refused. |
| Answer contradicting what was saved | The writer is given the actual contents of files created during the run, not just step summaries, and must flag any mismatch. |
| Duplicate side effects | Calendar events are idempotent: same title and start time returns "already exists". |
| Runaway loops and cost | Limits on steps, actions per step, and replans. Duplicate tool calls are detected and suppressed. |
| Arithmetic and date errors | `calculate` uses an AST whitelist evaluator, not `eval`. `get_time` and the clock in every prompt handle dates. |
| No record of what happened | Every call, tool result and approval decision goes to `.flute/audit.jsonl`, redacted. |

There is deliberately no `--yes` flag. Approval cannot be bypassed from config.

## Failure modes handled

- 429 and 5xx from free models: exponential backoff with jitter. The SDK's own retries are turned off so there is one retry policy, not two stacked ones.
- 200 OK with an empty completion or no `choices`: retried. This is common on free tiers.
- A model that rejects `reasoning`: retried once with reasoning off.
- Bad keys (401/403): fail fast, because retrying cannot fix them.
- Malformed JSON: up to two repair turns that show the model the parse error.
- Unknown tools, wrong argument types, unknown arguments: returned to the model as errors it can fix.
- A tool that throws an unexpected exception: caught and turned into an error result. The run continues.
- A step that runs out of budget: the model is told to finish with what it has. Otherwise the step is marked failed and replanning starts.

## Lessons from real runs

Tested against a free model, the first version failed in ways the offline tests did not catch:

- The executor ignored "do only this step" and did the whole task in step 1. Later steps then redid the work, so a 4-call task took 11 calls.
- A later step overwrote a correct note with a version number recalled from memory. The final answer still reported the correct value, because the writer only saw step summaries. The answer and the file disagreed.
- The same calendar event was written twice.

The fix in each case was to stop relying on the prompt alone: per-step tool permissions enforced in code, the writer reading the real files, and idempotent side effects. The prompt asks; the code makes sure.

## Tradeoffs worth discussing

- **JSON protocol vs native tool calling.** Native function calling is cleaner, but it is uneven on small and free models. A text JSON protocol works on any chat model. The price is that you have to own parsing and repair.
- **Plan-then-execute vs pure ReAct.** A plan gives the user a visible roadmap and gives each step a fresh, small context. The cost is an extra call, and a plan can be wrong. Replanning is what pays for that.
- **Fresh context per step.** Steps see summaries of earlier steps, not raw transcripts. This bounds tokens and stops one noisy page from polluting the rest of the run. The risk is that a summary drops a detail a later step needed.
- **Truncating tool output (4000 chars).** Cheaper and more focused, but the key fact can fall past the cut.
- **Calendar as .ics.** It works with every calendar app and needs no OAuth. It does not write to Google Calendar directly. That would be the next integration.
- **Block vs redact on outbound secrets.** Blocking is loud and can stop a legitimate task. Silent redaction would hide a leak attempt. flute blocks.
- **Dependency injection over globals.** `runtime.build_runtime` takes the model, UI and clock as arguments. That one seam is what makes the agent testable offline.

## Next steps

- Google Calendar and Gmail through OAuth instead of .ics and SMTP
- An eval set of tasks with expected outcomes, to measure accuracy over time
- A verifier pass that checks each `finish_step` result against its `done_when`
- Streaming tokens into the TUI
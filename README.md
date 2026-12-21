# flute

A plan-and-execute AI agent in Python, built to learn the engineering behind agents: control flow, failure handling, guardrails, and the tradeoffs between them. It runs on free OpenRouter models, in a colourful terminal UI.

You give it a task. It plans a short roadmap, works each step with tools, replans when a step fails for a fixable reason, stops when it should not continue, and writes a final answer from what actually happened. Breadth is not the goal: it should do a few things accurately.

## Disclaimer

flute is a work in progress. Expect rough edges and breaking changes.

flute can send emails, write files and create pages on your behalf, and it relies on language models that make mistakes. Its guardrails reduce risk but do not remove it. You are responsible for every action you approve and for how you configure it, including the credentials you give it. The software is provided as is, without warranty of any kind, and the author is not liable for any damage, data loss, cost or other consequence of using it.

## Run

```
cp .env.example .env      # fill in OPENROUTER_API_KEY and EXA_API_KEY
uv sync
uv run flute --check      # test keys, email login and Notion; sends nothing
uv run flute              # interactive TUI
uv run flute "find the next SpaceX launch date and add it to my calendar"
uv run pytest             # 54 offline tests, no keys or network
```

TUI commands: `/help`, `/tools`, `/time`, `/files`, `/log`, `/quit`. Ctrl+C stops a running task and shows a partial answer from the steps that finished.

## What it can do

| Tool | Needs | Changes state | Approval |
|---|---|---|---|
| get_time, calculate | nothing | no | no |
| web_search, read_url | EXA_API_KEY | no | no |
| read_file, list_files | nothing (workspace only) | no | no |
| write_file | nothing (workspace only) | yes | no |
| create_calendar_event (.ics file) | nothing | yes | no |
| send_email (one recipient, optional attachment) | SMTP settings | yes | yes |
| notion_search | NOTION_TOKEN | no | no |
| notion_create_page | NOTION_TOKEN | yes | yes |

## Status

Tested in real runs against free OpenRouter models: time and date reasoning, web search with citations, file writing, calendar events, and every guardrail in the table below.

Not yet verified end to end: sending email (SMTP setup still failing on the test machine) and the Notion tools. The offline tests cover their control flow, but not a real server.

## Configuration

All settings live in `.env`. See `.env.example` for the full list.

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | required | model access |
| `FLUTE_MODEL` | `google/gemma-4-26b-a4b-it:free` | main model |
| `FLUTE_FALLBACK_MODELS` | none | comma-separated models OpenRouter falls back to |
| `FLUTE_REASONING` | `1` | request reasoning tokens |
| `EXA_API_KEY` | none | web search and page reading |
| `FLUTE_TIMEZONE` | system | IANA timezone for "now", "tomorrow" and calendar events |
| `FLUTE_WORKSPACE` | next to `.env` | where files, events and the audit log go |
| `FLUTE_MAX_STEPS`, `FLUTE_MAX_ITERS`, `FLUTE_MAX_REPLANS` | 6, 6, 2 | per-plan and per-step limits |
| `FLUTE_MAX_SECONDS`, `FLUTE_MAX_CALLS` | 240, 30 | whole-run budget |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` | none | email |
| `FLUTE_USER_EMAIL` | none | what "email me" means; without it flute refuses instead of guessing |
| `FLUTE_EMAIL_ALLOWLIST` | none | allowed recipients, exact addresses or `@domain` |
| `NOTION_TOKEN` | none | Notion integration token |

## Layout

```
src/flute/
  __init__.py        version and app name
  __main__.py        python -m flute
  cli.py             argument parsing, .env loading, REPL loop
  doctor.py          `flute --check` configuration and connection tests
  config.py          Config dataclass read from the environment
  errors.py          exception hierarchy
  security.py        Redactor, Sandbox, URL guard, untrusted-output wrapper
  audit.py           JSONL audit log
  clock.py           single source of "now"
  llm.py             OpenRouter client with retry policy
  protocol.py        JSON extraction, validation and repair
  prompts.py         planner, executor and writer prompts
  agent.py           plan, execute, replan, stop, synthesize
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

## Architecture

Dependencies point one way: `errors` and `config` at the bottom, then `security`, `clock`, `audit`, `llm`, `protocol`, then `tools`, then `agent`, then `runtime`, `tui` and `cli` at the top. Nothing lower imports anything higher.

- **Config**: everything comes from `.env`, is validated once, and lives in a frozen dataclass.
- **Clock**: the only source of "now". It is injected, so tests freeze time.
- **LLM**: OpenRouter through the OpenAI SDK, with flute's own retry policy.
- **Protocol**: extract, validate, and repair the model's JSON.
- **Tools**: a typed registry. Each tool declares its parameters, whether it changes state, whether it needs approval, and checks to run before approval.
- **Agent**: talks to the front end only through the `UI` protocol, so the tests swap in a silent UI and a scripted fake model.

### The run loop

- **Planner**: one call. It sees the current time and the available and unavailable tools. It returns 1 to N steps. Each step has a `done_when` criterion and lists the state-changing tools it may use.
- **Executor**: for each step, a fresh conversation. It gets the goal, the roadmap with later steps marked "not yours", results from earlier steps, and the current step. It loops: think, pick one action, run the tool, observe. It stops when it calls `finish_step`.
- **Stop or replan**: tool results are classified as ok, error, blocked (guardrail), declined (user said no) or unavailable (bad credentials or unreachable server). Blocked, declined and unavailable end the run. Plain errors trigger a replan, at most `FLUTE_MAX_REPLANS` times, which must keep every target the user named.
- **Writer**: one call that turns step results into the answer. It sees the actual contents of files created in the run, may only cite URLs that tools returned, and must not claim actions that no step confirms. If it fails, flute shows the raw step results instead.

## Safeguards

| Risk | Defense |
|---|---|
| Prompt injection from web pages or files | Tool output is wrapped in `<tool_output>` tags and marked untrusted. The wrapper cannot be closed early. Every side effect still needs human approval, which is the real backstop. |
| Leaking keys | All tool output is redacted before the model sees it. Outbound payloads (search queries, URLs, email, Notion) are hard blocked, not silently redacted, if they contain a secret. |
| File system escape | All file access is confined to the workspace. Traversal, absolute paths, symlinks out, `.env*` and the audit directory are blocked. |
| SSRF | read_url only accepts public http(s) hosts. |
| Wrong or invented recipient | One recipient per email, address validation, placeholder domains (`example.com`, `.test`) blocked, optional allowlist, and "me" only resolves through `FLUTE_USER_EMAIL`. |
| Approving something that will be refused | Guardrails (recipient, allowlist, leak check, attachment) run before the approval prompt, not after. |
| Retrying after "no" | A declined or unavailable tool cannot be used again in the same task, and is never re-prompted. |
| A step doing another step's work | The plan declares which state-changing tools each step may use. The executor enforces it in code. |
| Answer contradicting what was saved | The writer reads the real files and must flag any mismatch with step results. |
| Duplicate side effects | Calendar events are idempotent: same title and start time returns "already exists". |
| A run that never ends | Whole-run time and call budget. On budget or Ctrl+C, flute stops and shows a partial answer built without another model call. |
| Runaway loops and cost | Limits on steps, actions per step, and replans. Exact repeat calls and reworded repeat searches are refused. |
| Arithmetic and date errors | `calculate` uses an AST whitelist evaluator, not `eval`. `get_time` and the clock in every prompt handle dates. |
| No record of what happened | Every call, tool result, approval and stop goes to `.flute/audit.jsonl`, redacted. |

There is deliberately no `--yes` flag. Approval cannot be bypassed from config.

## Failure handling

- 429 from free models: waits for `Retry-After` when the server sends it, otherwise exponential backoff with jitter. Each wait is shown in the UI. The SDK's own retries are off, so there is one retry policy, not two stacked ones.
- 5xx, timeouts, and 200 OK with an empty completion or no `choices`: retried with backoff.
- A model that rejects `reasoning`: retried once with reasoning off.
- Bad keys (401/403): fail fast, because retrying cannot fix them.
- Malformed JSON: up to two repair turns that show the model the parse error.
- Unknown tools, wrong argument types, unknown arguments: returned to the model as errors it can fix.
- SMTP login, connection, DNS, TLS and timeout failures: classified as unavailable, so the run stops instead of retrying.
- A tool that throws an unexpected exception: caught and turned into an error result. The run continues.
- A step that runs out of actions: told to finish with what it has; otherwise marked failed.
- Information that does not exist (for example a forecast nobody publishes): reported as the answer, not treated as a failure.

## Tradeoffs worth discussing

- **JSON protocol vs native tool calling.** Native function calling is cleaner, but uneven on small and free models. A text JSON protocol works on any chat model. The price is owning parsing and repair.
- **Plan-then-execute vs pure ReAct.** A plan gives a visible roadmap, a fresh small context per step, and a place to declare permissions. The cost is an extra call, and a plan can be wrong. Replanning pays for that.
- **Prompt vs code enforcement.** Early runs showed models ignoring "do only this step". Anything that must not happen is now checked in code; the prompt only explains why.
- **Fresh context per step.** Steps see summaries of earlier steps, not raw transcripts. This bounds tokens and stops one noisy page from polluting the rest of the run. The risk is that a summary drops a detail a later step needed.
- **Stop vs replan.** Replanning helps with fixable errors and hurts everywhere else: it routed around guardrails, re-asked declined approvals, and retried dead connections. flute classifies errors by who can fix them.
- **Truncating tool output (4000 chars).** Cheaper and more focused, but the key fact can fall past the cut.
- **Calendar as .ics.** It works with every calendar app and needs no OAuth, but does not write to Google Calendar directly.
- **Block vs redact on outbound secrets.** Blocking is loud and can stop a legitimate task. Silent redaction would hide a leak attempt. flute blocks.
- **Dependency injection over globals.** `runtime.build_runtime` takes the model, UI and clock as arguments. That one seam makes the agent testable offline.

## Next steps

- Get email and Notion verified end to end
- An eval set of tasks with expected outcomes, to measure accuracy across models
- A verifier pass that checks each `finish_step` result against its `done_when`
- One step per question instead of one step per tool
- Ask for missing inputs instead of doing adjacent work
- Google Calendar and Gmail through OAuth
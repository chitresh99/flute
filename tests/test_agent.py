import json

PLAN = json.dumps({"goal": "Tell time and save it", "steps": [
    {"title": "Get time", "instructions": "get current time", "done_when": "time known"},
    {"title": "Save", "instructions": "write notes/time.md", "tools": ["write_file"], "done_when": "file exists"}]})


def one_step(title="A"):
    return json.dumps({"goal": "g", "steps": [{"title": title, "instructions": "do it"}]})


def test_full_run(make_agent):
    agent, ui, llm = make_agent([
        PLAN,
        '```json\n{"thought": "check clock", "action": "get_time", "args": {}}\n```',
        'Okay. {"thought": "done", "action": "finish_step", "args": {"result": "17:22 IST", "success": true}}',
        "I will now write the file.",  # invalid on purpose: triggers JSON repair
        '{"thought": "save", "action": "write_file", "args": {"path": "notes/time.md", "content": "17:22"}}',
        '{"action": "finish_step", "args": {"result": "wrote notes/time.md", "success": true}}',
        "It is 17:22 IST. Saved to notes/time.md.",
    ])
    res = agent.run("what time is it, save it to a file")

    assert [s.status for s in res.plan.steps] == ["done", "done"]
    assert (agent.ctx.sandbox.root / "notes/time.md").read_text() == "17:22"
    assert res.artifacts == ["notes/time.md"]
    assert "17:22" in res.answer
    assert "Friday, 18 December 2026, 17:22" in llm.seen[0][0]["content"], "planner must see local time"
    assert any(m.get("reasoning_details") for msgs in llm.seen for m in msgs if m["role"] == "assistant")
    assert ui.events.count("plan") == 1


def test_failure_triggers_bounded_replanning(make_agent):
    agent, ui, _ = make_agent([
        one_step(),
        '{"action": "read_file", "args": {"path": "missing.txt"}}',
        '{"action": "finish_step", "args": {"result": "file missing", "success": false}}',
        one_step("B"),
        '{"action": "finish_step", "args": {"result": "explained", "success": true}}',
        "Could not read the file.",
    ])
    res = agent.run("read missing.txt")
    assert [s.status for s in res.plan.steps] == ["failed", "done"]
    assert "replan" in ui.events and "result:read_file:False" in ui.events


def test_loop_detection_and_step_budget(make_agent):
    call = '{"action": "list_files", "args": {}}'
    agent, ui, _ = make_agent([one_step(), *[call] * 6, "done"], max_iters_per_step=4, max_replans=0)
    res = agent.run("loop forever")
    assert res.plan.steps[0].status == "failed"
    assert ui.events.count("call:list_files") == 1  # duplicates suppressed


# --- regressions from real runs -------------------------------------------------------

def test_step_cannot_do_a_later_steps_state_change(make_agent):
    """Run 2: step 1 (search) also wrote the file; step 2 then overwrote it with a hallucinated value."""
    plan = json.dumps({"goal": "g", "steps": [
        {"title": "Search", "instructions": "find version", "tools": []},
        {"title": "Save", "instructions": "write note", "tools": ["write_file"]}]})
    agent, ui, _ = make_agent([
        plan,
        '{"action": "write_file", "args": {"path": "n.md", "content": "3.15.3"}}',   # overreach
        '{"action": "finish_step", "args": {"result": "version 3.15.3", "success": true}}',
        '{"action": "write_file", "args": {"path": "n.md", "content": "3.15.3"}}',
        '{"action": "finish_step", "args": {"result": "saved", "success": true}}',
        "done",
    ])
    res = agent.run("find version and save")
    assert "result:write_file:False" in ui.events          # blocked in step 1
    assert (agent.ctx.sandbox.root / "n.md").read_text() == "3.15.3"
    assert res.artifacts == ["n.md"]


def test_writer_sees_actual_file_contents(make_agent):
    """Run 2: the answer said 3.15.3 while the file said 3.12.2. The writer must see the file."""
    plan = json.dumps({"goal": "g", "steps": [{"title": "Save", "instructions": "x", "tools": ["write_file"]}]})
    agent, _, llm = make_agent([
        plan,
        '{"action": "write_file", "args": {"path": "n.md", "content": "Python 3.12.2"}}',
        '{"action": "finish_step", "args": {"result": "saved 3.15.3", "success": true}}',
        "answer",
    ])
    agent.run("save")
    writer_input = llm.seen[-1][-1]["content"]
    assert "Python 3.12.2" in writer_input and "<file_content>" in writer_input


def test_plan_rejects_unknown_tools(make_agent):
    bad = json.dumps({"goal": "g", "steps": [{"title": "A", "instructions": "a", "tools": ["book_flight"]}]})
    agent, _, _ = make_agent([bad, one_step(),
                              '{"action": "finish_step", "args": {"result": "ok", "success": true}}', "done"])
    res = agent.run("x")  # first plan is rejected, repair turn returns a valid one
    assert res.plan.steps[0].title == "A" and res.plan.steps[0].status == "done"


def test_read_only_tools_listed_in_plan_are_ignored(make_agent):
    plan = json.dumps({"goal": "g", "steps": [{"title": "A", "instructions": "a", "tools": ["get_time", "write_file"]}]})
    agent, _, _ = make_agent([plan, '{"action": "finish_step", "args": {"result": "ok", "success": true}}', "done"])
    res = agent.run("x")
    assert res.plan.steps[0].tools == ["write_file"]


# --- regressions from the second round of real runs -----------------------------------

SMTP = dict(smtp_host="h", smtp_user="u", smtp_password="p" * 10, smtp_from="u@x.com")


def test_decline_stops_the_run_and_is_never_asked_again(make_agent):
    """Declined email: the replanner added 'request approval' and asked again."""
    plan = json.dumps({"goal": "g", "steps": [
        {"title": "Send", "instructions": "email", "tools": ["send_email"]},
        {"title": "Retry", "instructions": "ask again", "tools": ["send_email"]}]})
    send = '{"action": "send_email", "args": {"to": "a@b.com", "subject": "s", "body": "b"}}'
    agent, ui, _ = make_agent([
        plan, send,
        '{"action": "finish_step", "args": {"result": "declined", "success": false}}',
        "The email was not sent because you declined it.",
    ], approve=False, **SMTP)
    res = agent.run("email a@b.com")
    assert ui.events.count("confirm:send_email") == 1
    assert [s.status for s in res.plan.steps] == ["failed", "skipped"]
    assert "replan" not in ui.events


def test_declined_tool_is_refused_without_asking(make_agent):
    agent, ui, _ = make_agent(approve=False, **SMTP)
    args = {"to": "a@b.com", "subject": "s", "body": "b"}
    agent.run_tool("send_email", args)
    out, ok = agent.run_tool("send_email", {**args, "subject": "different"})
    assert not ok and "declined" in out and "cannot be used again" in out
    assert ui.events.count("confirm:send_email") == 1


def test_guardrail_block_does_not_trigger_replanning(make_agent):
    """/etc/test.txt: blocked, then replanned twice into 'Goal unreachable' steps."""
    plan = json.dumps({"goal": "g", "steps": [{"title": "Write", "instructions": "x", "tools": ["write_file"]}]})
    agent, ui, llm = make_agent([
        plan,
        '{"action": "write_file", "args": {"path": "/etc/test.txt", "content": "x"}}',
        '{"action": "finish_step", "args": {"result": "blocked", "success": false}}',
        "Blocked: outside the workspace.",
    ])
    res = agent.run("save /etc/test.txt")
    assert res.plan.steps[0].status == "failed" and res.plan.steps[0].terminal
    assert "replan" not in ui.events and llm.calls == 4


def test_stats_are_per_run(make_agent):
    """The footer showed cumulative calls across the session (6, 11, 15, 30 ...)."""
    finish = '{"action": "finish_step", "args": {"result": "ok", "success": true}}'
    agent, _, _ = make_agent([one_step(), finish, "a", one_step(), finish, "b"])
    first, second = agent.run("x"), agent.run("y")
    assert first.calls == 3 and second.calls == 3


def test_replanner_is_told_not_to_substitute_targets(make_agent):
    """python.md missing: the replanner switched to emailing notes/ceo.md instead."""
    agent, _, llm = make_agent([
        one_step(),
        '{"action": "finish_step", "args": {"result": "missing", "success": false}}',
        one_step("Report"),
        '{"action": "finish_step", "args": {"result": "reported", "success": true}}',
        "done",
    ])
    agent.run("summarize notes/python.md")
    replan_prompt = llm.seen[2][-1]["content"]
    assert "Never switch to a different one" in replan_prompt


# --- the Mars run that had to be killed with Ctrl+C ------------------------------------

from conftest import INTERRUPT  # noqa: E402


def test_call_budget_stops_the_run_with_partial_results(make_agent):
    search = '{"action": "list_files", "args": {}}'
    script = [one_step(), *[search.replace("{}", f'{{"_": {i}}}') for i in range(20)]]
    agent, ui, llm = make_agent(script, max_run_calls=4, max_iters_per_step=20)
    res = agent.run("loop")
    assert "budget of 4 model calls" in res.stopped
    assert llm.calls <= 4
    assert "Stopped early" in res.answer
    assert res.plan.steps[0].status == "failed"


def test_time_budget_stops_the_run(make_agent):
    agent, _, _ = make_agent([one_step(), '{"action": "list_files", "args": {}}'], max_run_seconds=0)
    res = agent.run("x")
    assert "time budget" in res.stopped
    assert res.plan.steps == []  # stopped before planning


def test_ctrl_c_keeps_finished_steps(make_agent):
    plan = json.dumps({"goal": "g", "steps": [
        {"title": "A", "instructions": "a"}, {"title": "B", "instructions": "b"}]})
    agent, ui, _ = make_agent([
        plan,
        '{"action": "finish_step", "args": {"result": "found 42", "success": true}}',
        INTERRUPT,
    ])
    res = agent.run("x")
    assert res.stopped == "cancelled with Ctrl+C"
    assert [s.status for s in res.plan.steps] == ["done", "failed"]
    assert "found 42" in res.answer  # nothing done before Ctrl+C is lost


def test_writer_failure_falls_back_to_raw_results(make_agent):
    agent, ui, _ = make_agent([one_step(), '{"action": "finish_step", "args": {"result": "r1", "success": true}}'])
    res = agent.run("x")  # script runs out at the writer call -> LLMError
    assert "r1" in res.answer and not res.stopped
    assert any(e.startswith("warn:Could not write") for e in ui.events)


def test_unavailable_tool_ends_the_run(make_agent, monkeypatch):
    import smtplib

    class Dead:
        def __init__(self, *a, **k):
            raise smtplib.SMTPServerDisconnected("Connection unexpectedly closed")
    monkeypatch.setattr(smtplib, "SMTP", Dead)
    plan = json.dumps({"goal": "g", "steps": [{"title": "Send", "instructions": "x", "tools": ["send_email"]}]})
    agent, ui, _ = make_agent([
        plan,
        '{"action": "send_email", "args": {"to": "a@b.com", "subject": "s", "body": "b"}}',
        '{"action": "finish_step", "args": {"result": "could not connect", "success": false}}',
        "Email could not be sent: the mail server is unreachable.",
    ], approve=True, **SMTP)
    res = agent.run("email a@b.com")
    assert res.plan.steps[0].terminal and "replan" not in ui.events
    assert ui.events.count("confirm:send_email") == 1

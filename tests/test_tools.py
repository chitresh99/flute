import pytest

from flute.errors import ToolError
from flute.tools.basics import safe_eval


def test_calculator_is_exact():
    assert safe_eval("(1200*0.18)+40") == 256.0
    assert safe_eval("2^10") == 1024


@pytest.mark.parametrize("bad", ["__import__('os')", "a+1", "9**9999"])
def test_calculator_refuses_code(bad):
    with pytest.raises(ToolError):
        safe_eval(bad)


def test_calendar_event_timezone_escaping_and_past_warning(make_agent):
    agent, _, _ = make_agent()
    out = agent.tools["create_calendar_event"].fn(title="Sync, with team; Q1", start="2026-12-20T15:00")
    text = next((agent.ctx.sandbox.root / "calendar").glob("*.ics")).read_bytes().decode()
    assert "DTSTART:20261220T093000Z" in text  # 15:00 IST == 09:30 UTC
    assert "SUMMARY:Sync\\, with team\\; Q1" in text
    assert "\r\n" in text and "WARNING" not in out
    assert "WARNING" in agent.tools["create_calendar_event"].fn(title="old", start="2026-01-01T10:00")


def test_tool_arguments_are_type_checked(make_agent):
    agent, _, _ = make_agent()
    t = agent.tools["web_search"]
    assert t.validate({"query": "x", "num_results": "3"}) == {"query": "x", "num_results": 3}
    for bad in [{}, {"query": 5}, {"query": "x", "evil": 1}]:
        with pytest.raises(ToolError):
            t.validate(bad)


def test_side_effects_need_approval(make_agent):
    smtp = dict(smtp_host="h", smtp_user="u", smtp_password="p" * 10, smtp_from="u@x.com")
    agent, ui, _ = make_agent(approve=False, **smtp)
    out, ok = agent.run_tool("send_email", {"to": "a@b.com", "subject": "s", "body": "b"})
    assert not ok and "DECLINED" in out and "confirm:send_email" in ui.events


def test_leak_guard_applies_even_after_approval(make_agent):
    agent, _, _ = make_agent(approve=True, smtp_host="h", smtp_user="u",
                             smtp_password="pw-1234567890", smtp_from="u@x.com")
    out, ok = agent.run_tool("send_email", {"to": "a@b.com", "subject": "s", "body": "pw-1234567890"})
    assert not ok and "Blocked" in out


def test_email_allowlist(make_agent):
    agent, _, _ = make_agent(approve=True, smtp_host="h", smtp_user="u", smtp_password="p" * 10,
                             smtp_from="u@x.com", email_allowlist=("@mycompany.com",))
    out, ok = agent.run_tool("send_email", {"to": "x@evil.com", "subject": "s", "body": "b"})
    assert not ok and "ALLOWLIST" in out


def test_audit_log_and_tool_output_are_redacted(make_agent):
    agent, _, _ = make_agent()
    agent.run_tool("write_file", {"path": "k.txt", "content": "token sk-or-v1-" + "z" * 40})
    log = (agent.ctx.sandbox.root / ".flute" / "audit.jsonl").read_text()
    assert "zzzz" not in log and "[REDACTED]" in log
    assert "[REDACTED]" in agent.run_tool("read_file", {"path": "k.txt"})[0]


def test_calendar_event_is_idempotent(make_agent):
    """Run 2: the same event was created twice and the artifact list had duplicates."""
    agent, _, _ = make_agent()
    fn = agent.tools["create_calendar_event"].fn
    fn(title="Upgrade Python", start="2026-12-22T09:00")
    second = fn(title="Upgrade Python", start="2026-12-22T09:00")
    assert "already exists" in second
    assert len(list((agent.ctx.sandbox.root / "calendar").glob("*.ics"))) == 1
    assert agent.ctx.artifacts == ["calendar/20261222-0900-upgrade-python.ics"]


def test_reworded_searches_are_refused():
    """Mars: five near-identical searches across two steps. Exact-match loop detection missed them."""
    from flute.tools.web import too_similar
    seen = ["Mars weather forecast December 23 2026 Celsius"]
    assert too_similar("Mars weather forecast December 23 2026 temperature Celsius", seen)
    assert too_similar("Mars daily weather forecast December 23 2026", seen)
    assert not too_similar("Curiosity rover REMS latest temperature reading", seen)


def test_placeholder_recipient_is_blocked(make_agent):
    """'email me' with no address configured: the model invented user@example.com."""
    agent, ui, _ = make_agent(approve=True, smtp_host="h", smtp_user="u",
                              smtp_password="p" * 10, smtp_from="u@x.com")
    out, ok = agent.run_tool("send_email", {"to": "user@example.com", "subject": "s", "body": "b"})
    assert not ok and "placeholder" in out
    assert "confirm:send_email" not in ui.events  # blocked before the approval prompt


def test_send_email_description_explains_me(make_agent):
    agent, _, _ = make_agent(user_email="me@mine.com", smtp_host="h", smtp_user="u",
                             smtp_password="p" * 10, smtp_from="u@x.com")
    assert "me@mine.com" in agent.tools["send_email"].description
    agent2, _, _ = make_agent()
    assert "Never guess" in agent2.tools["send_email"].description


def test_retry_delay_honours_retry_after():
    from flute.llm import retry_delay
    assert retry_delay(1, "7") == 7.0
    assert retry_delay(1, "500") == 60.0          # capped
    assert 0 < retry_delay(1, None) <= 2          # backoff with jitter
    assert 0 < retry_delay(1, "Wed, 21 Oct 2026 07:28:00 GMT") <= 2  # date form falls back


# --- SMTP "Connection unexpectedly closed", approved three times -----------------------

class _DeadSMTP:
    def __init__(self, *a, **k):
        import smtplib
        raise smtplib.SMTPServerDisconnected("Connection unexpectedly closed")


def test_dead_smtp_connection_is_unavailable_and_asked_once(make_agent, monkeypatch):
    import smtplib
    monkeypatch.setattr(smtplib, "SMTP", _DeadSMTP)
    agent, ui, _ = make_agent(approve=True, smtp_host="smtp.gmail.com", smtp_user="u",
                              smtp_password="p" * 10, smtp_from="u@x.com")
    args = {"to": "a@b.com", "subject": "s", "body": "b"}
    out, ok = agent.run_tool("send_email", args)
    assert not ok and "Could not connect to smtp.gmail.com:587" in out
    out2, ok2 = agent.run_tool("send_email", args)
    assert not ok2 and "cannot be used again" in out2
    assert ui.events.count("confirm:send_email") == 1


def test_check_reports_smtp_failure_without_sending(monkeypatch):
    import smtplib

    from flute.config import Config
    from flute.doctor import run_checks
    monkeypatch.setattr(smtplib, "SMTP", _DeadSMTP)
    cfg = Config(openrouter_api_key="k" * 20, smtp_host="smtp.gmail.com", smtp_user="u",
                 smtp_password="p" * 10, smtp_from="u@x.com")
    email = next(c for c in run_checks(cfg) if c.name == "Email (SMTP)")
    assert email.ok is False and "Could not connect" in email.detail

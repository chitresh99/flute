"""Email over SMTP. Side effect: requires user approval."""

from __future__ import annotations

import contextlib
import mimetypes
import re
import smtplib
import socket
import ssl
from email.message import EmailMessage
from typing import Iterator

from flute.config import Config
from flute.errors import SecurityError, ToolError, ToolUnavailable
from flute.tools.base import Param, Tool, ToolContext


# RFC 2606 / 6761 reserved names. A model that invents a recipient almost always lands here.
_RESERVED = ("@example.com", "@example.org", "@example.net", ".example", ".test", ".invalid", ".localhost")


@contextlib.contextmanager
def smtp_session(cfg: Config) -> Iterator[smtplib.SMTP]:
    """Open an authenticated SMTP session. Connection and login problems are ToolUnavailable:
    they come from configuration or the network, and a retry in the same run cannot fix them."""
    where = f"{cfg.smtp_host}:{cfg.smtp_port}"
    try:
        if cfg.smtp_port == 465:
            s: smtplib.SMTP = smtplib.SMTP_SSL(cfg.smtp_host, cfg.smtp_port, timeout=30)
        else:
            s = smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=30)
            s.starttls()
        s.login(cfg.smtp_user, cfg.smtp_password)
    except smtplib.SMTPAuthenticationError as e:
        raise ToolUnavailable(f"{where} rejected the login ({e.smtp_code}). For Gmail, SMTP_PASSWORD must be "
                              "an App Password, and SMTP_USER the full address.") from e
    except (smtplib.SMTPServerDisconnected, smtplib.SMTPConnectError, ConnectionError,
            socket.gaierror, TimeoutError, ssl.SSLError, OSError) as e:
        raise ToolUnavailable(f"Could not connect to {where} ({e}). Port 587 uses STARTTLS and 465 uses SSL; "
                              "check SMTP_HOST and SMTP_PORT, and whether this network blocks them. "
                              "Run `uv run flute --check` to test.") from e
    try:
        yield s
    finally:
        with contextlib.suppress(Exception):
            s.quit()


def tools(ctx: ToolContext) -> list[Tool]:
    cfg, sb, rd = ctx.cfg, ctx.sandbox, ctx.redactor

    def check(to: str, subject: str, body: str, attachment: str = "") -> None:
        """Everything that can refuse the email, run before the user is asked to approve it."""
        addr = to.strip().lower()
        if not re.fullmatch(r"[^@\s,;]+@[^@\s,;]+\.[a-z]{2,}", addr):
            raise ToolError(f"Invalid single email address: {to!r}")
        if addr.endswith(_RESERVED):
            raise SecurityError(f"Blocked: {addr} is a placeholder address. Never invent a recipient.")
        if cfg.email_allowlist and not any(addr == a or (a.startswith("@") and addr.endswith(a))
                                           for a in cfg.email_allowlist):
            raise SecurityError(f"Blocked: {addr} is not in FLUTE_EMAIL_ALLOWLIST.")
        rd.guard_outbound("email", to, subject, body)
        if attachment and not sb.resolve(attachment).is_file():
            raise ToolError(f"Attachment {attachment} not found.")

    def send_email(to: str, subject: str, body: str, attachment: str = "") -> str:
        check(to, subject, body, attachment)
        addr = to.strip().lower()
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = cfg.smtp_from, addr, subject
        msg.set_content(body)
        if attachment:
            p = sb.resolve(attachment)
            if not p.is_file():
                raise ToolError(f"Attachment {attachment} not found.")
            data = p.read_bytes()
            rd.guard_outbound("email attachment", data.decode("utf-8", errors="ignore"))
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            maintype, subtype = ctype.split("/", 1)
            msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=p.name)
        with smtp_session(cfg) as s:
            try:
                s.send_message(msg)
            except smtplib.SMTPRecipientsRefused as e:
                raise ToolError(f"The server refused the recipient {addr}: {e}") from e
            except smtplib.SMTPServerDisconnected as e:
                raise ToolUnavailable(f"The mail server closed the connection while sending ({e}).") from e
            except smtplib.SMTPException as e:
                raise ToolError(f"Email failed: {e}") from e
        return f"Email sent to {addr} with subject {subject!r}."

    me = (f"When the user says 'me', the recipient is {cfg.user_email}." if cfg.user_email else
          "The user's own address is NOT configured: if they say 'me', fail the step and say "
          "FLUTE_USER_EMAIL is not set. Never guess an address.")
    return [
        Tool("send_email", f"Send an email to ONE recipient, optionally attaching a workspace file. {me}",
             {"to": Param(str, True, "recipient address"), "subject": Param(str, True, "subject line"),
              "body": Param(str, True, "plain text body"), "attachment": Param(str, False, "workspace path")},
             send_email, side_effect=True, mutates=True, precheck=check, available=cfg.email_enabled,
             unavailable_reason="SMTP_HOST / SMTP_USER / SMTP_PASSWORD not set"),
    ]

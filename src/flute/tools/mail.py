"""Email over SMTP. Side effect: requires user approval."""

from __future__ import annotations

import mimetypes
import re
import smtplib
from email.message import EmailMessage

from flute.errors import SecurityError, ToolError
from flute.tools.base import Param, Tool, ToolContext


# RFC 2606 / 6761 reserved names. A model that invents a recipient almost always lands here.
_RESERVED = ("@example.com", "@example.org", "@example.net", ".example", ".test", ".invalid", ".localhost")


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
        try:
            if cfg.smtp_port == 465:
                with smtplib.SMTP_SSL(cfg.smtp_host, cfg.smtp_port, timeout=30) as s:
                    s.login(cfg.smtp_user, cfg.smtp_password)
                    s.send_message(msg)
            else:
                with smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=30) as s:
                    s.starttls()
                    s.login(cfg.smtp_user, cfg.smtp_password)
                    s.send_message(msg)
        except (smtplib.SMTPException, OSError) as e:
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

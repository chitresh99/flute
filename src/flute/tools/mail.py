"""Email over SMTP. Side effect: requires user approval."""

from __future__ import annotations

import mimetypes
import re
import smtplib
from email.message import EmailMessage

from flute.errors import SecurityError, ToolError
from flute.tools.base import Param, Tool, ToolContext


def tools(ctx: ToolContext) -> list[Tool]:
    cfg, sb, rd = ctx.cfg, ctx.sandbox, ctx.redactor

    def send_email(to: str, subject: str, body: str, attachment: str = "") -> str:
        addr = to.strip().lower()
        if not re.fullmatch(r"[^@\s,;]+@[^@\s,;]+\.[a-z]{2,}", addr):
            raise ToolError(f"Invalid single email address: {to!r}")
        if cfg.email_allowlist and not any(
            addr == a or (a.startswith("@") and addr.endswith(a))
            for a in cfg.email_allowlist
        ):
            raise SecurityError(f"Blocked: {addr} is not in FLUTE_EMAIL_ALLOWLIST.")
        rd.guard_outbound("email", to, subject, body)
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
            msg.add_attachment(
                data, maintype=maintype, subtype=subtype, filename=p.name
            )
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

    return [
        Tool(
            "send_email",
            "Send an email to ONE recipient, optionally attaching a workspace file.",
            {
                "to": Param(str, True, "recipient address"),
                "subject": Param(str, True, "subject line"),
                "body": Param(str, True, "plain text body"),
                "attachment": Param(str, False, "workspace path"),
            },
            send_email,
            side_effect=True,
            mutates=True,
            available=cfg.email_enabled,
            unavailable_reason="SMTP_HOST / SMTP_USER / SMTP_PASSWORD not set",
        ),
    ]

"""Headless validated SMTP mailer supporting STARTTLS, SSL, plain relay, and async send."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from email.message import EmailMessage
from email.utils import formataddr
import mimetypes
from pathlib import Path
import queue
import re
import smtplib
import ssl
import threading
from typing import Any, Callable, Mapping

from attendance_app.config import EMAIL_PATTERN, SmtpSettings, validate_smtp_settings

_TEMPLATE_KEY_RE = re.compile(r"\{([A-Za-z0-9_]+)\}")


@dataclass(frozen=True)
class EmailDeliveryResult:
    """Result payload emitted by send_attendance_email_async."""

    success: bool
    recipient: str
    subject: str
    attachment_path: Path | None
    error: Exception | None = None


def validate_recipient_email(recipient_email: str) -> str:
    """Validate and return stripped recipient email or raise ValueError."""
    if not isinstance(recipient_email, str):
        raise ValueError("Recipient email must be a string.")
    if "\r" in recipient_email or "\n" in recipient_email:
        raise ValueError("Recipient email must not contain CR or LF characters.")
    clean = recipient_email.strip()
    if not EMAIL_PATTERN.match(clean):
        raise ValueError(f"Invalid recipient email address: {recipient_email!r}")
    return clean


def format_email_template(template: str, variables: Mapping[str, Any]) -> str:
    """Safely substitute {known_key} tokens while preserving unknown/literal braces."""
    if not isinstance(template, str):
        raise ValueError("Email template must be a string.")
    return _TEMPLATE_KEY_RE.sub(
        lambda m: str(variables[m.group(1)]) if m.group(1) in variables else m.group(0),
        template,
    )


def _resolve_subject_and_body(
    smtp_cfg: SmtpSettings,
    clean_recipient: str,
    subject: str | None,
    body: str | None,
    template_vars: Mapping[str, Any] | None,
) -> tuple[str, str]:
    now = datetime.now()
    vars_dict: dict[str, Any] = {
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "date": now.strftime("%Y-%m-%d"),
        "recipient": clean_recipient,
        "sender": smtp_cfg.email.strip(),
        "sender_name": smtp_cfg.sender_name.strip(),
    }
    if template_vars:
        vars_dict.update(template_vars)

    if subject is not None and subject.strip():
        resolved_subject = subject
    else:
        resolved_subject = format_email_template(smtp_cfg.subject_template, vars_dict)
    resolved_subject = resolved_subject.replace("\r", " ").replace("\n", " ").strip()
    if not resolved_subject:
        raise ValueError("Email subject must not be empty.")

    if body is not None:
        resolved_body = body
    else:
        resolved_body = format_email_template(smtp_cfg.body_template, vars_dict)

    return resolved_subject, resolved_body


def send_attendance_email(
    smtp_cfg: SmtpSettings,
    recipient_email: str,
    attachment_path: str | Path | None = None,
    subject: str | None = None,
    body: str | None = None,
    *,
    template_vars: Mapping[str, Any] | None = None,
    ssl_context: ssl.SSLContext | None = None,
) -> None:
    """Validate config, recipient, and attachment BEFORE connecting, then send via SMTP."""
    errors = validate_smtp_settings(smtp_cfg)
    if errors:
        raise ValueError("; ".join(errors))

    clean_recipient = validate_recipient_email(recipient_email)

    att_path: Path | None = None
    att_bytes: bytes | None = None
    if attachment_path is not None:
        att_path = Path(attachment_path)
        if not att_path.exists():
            raise FileNotFoundError(f"Attachment not found: {att_path}")
        if not att_path.is_file():
            raise OSError(f"Attachment is not a regular file: {att_path}")
        att_bytes = att_path.read_bytes()

    resolved_subject, resolved_body = _resolve_subject_and_body(
        smtp_cfg=smtp_cfg,
        clean_recipient=clean_recipient,
        subject=subject,
        body=body,
        template_vars=template_vars,
    )

    sender = smtp_cfg.email.strip()
    sender_name = smtp_cfg.sender_name.strip()
    if "\r" in sender_name or "\n" in sender_name:
        raise ValueError("sender_name must not contain CR or LF characters.")
    from_header = formataddr((sender_name, sender)) if sender_name else sender

    msg = EmailMessage()
    msg["From"] = from_header
    msg["To"] = clean_recipient
    msg["Subject"] = resolved_subject
    msg.set_content(resolved_body, subtype="plain", charset="utf-8")

    if att_path is not None and att_bytes is not None:
        guessed_type, _ = mimetypes.guess_type(att_path.name)
        if guessed_type and "/" in guessed_type:
            maintype, subtype = guessed_type.split("/", 1)
        else:
            maintype, subtype = "application", "octet-stream"
        msg.add_attachment(
            att_bytes,
            maintype=maintype,
            subtype=subtype,
            filename=att_path.name,
        )

    host = smtp_cfg.smtp_server.strip()
    port = int(smtp_cfg.smtp_port)
    timeout = float(smtp_cfg.timeout_seconds)

    if smtp_cfg.security_mode == "ssl":
        ctx = ssl_context if ssl_context is not None else ssl.create_default_context()
        with smtplib.SMTP_SSL(host, port, timeout=timeout, context=ctx) as server:
            server.ehlo()
            server.login(sender, smtp_cfg.password)
            server.send_message(msg, from_addr=sender, to_addrs=[clean_recipient])
    elif smtp_cfg.security_mode == "starttls":
        ctx = ssl_context if ssl_context is not None else ssl.create_default_context()
        with smtplib.SMTP(host, port, timeout=timeout) as server:
            server.ehlo()
            server.starttls(context=ctx)
            server.ehlo()
            server.login(sender, smtp_cfg.password)
            server.send_message(msg, from_addr=sender, to_addrs=[clean_recipient])
    elif smtp_cfg.security_mode == "none":
        with smtplib.SMTP(host, port, timeout=timeout) as server:
            server.ehlo()
            if smtp_cfg.password:
                server.login(sender, smtp_cfg.password)
            server.send_message(msg, from_addr=sender, to_addrs=[clean_recipient])
    else:
        raise ValueError(f"Unsupported security_mode: {smtp_cfg.security_mode!r}")


def send_attendance_email_async(
    smtp_cfg: SmtpSettings,
    recipient_email: str,
    attachment_path: str | Path | None = None,
    subject: str | None = None,
    body: str | None = None,
    *,
    template_vars: Mapping[str, Any] | None = None,
    ssl_context: ssl.SSLContext | None = None,
    on_complete: Callable[[EmailDeliveryResult], None] | None = None,
    result_queue: queue.Queue[EmailDeliveryResult] | None = None,
) -> threading.Thread:
    """Send an attendance email on a daemon thread and emit EmailDeliveryResult."""
    att_obj = Path(attachment_path) if attachment_path is not None else None
    clean_recipient_str = (
        recipient_email.strip() if isinstance(recipient_email, str) else str(recipient_email)
    )

    def _worker() -> None:
        resolved_subject = subject or ""
        effective_subject = subject
        try:
            if isinstance(smtp_cfg, SmtpSettings) and not resolved_subject.strip():
                try:
                    resolved_subject, _ = _resolve_subject_and_body(
                        smtp_cfg=smtp_cfg,
                        clean_recipient=clean_recipient_str,
                        subject=subject,
                        body=body,
                        template_vars=template_vars,
                    )
                    effective_subject = resolved_subject
                except Exception:
                    resolved_subject = subject or ""

            send_attendance_email(
                smtp_cfg=smtp_cfg,
                recipient_email=recipient_email,
                attachment_path=attachment_path,
                subject=effective_subject,
                body=body,
                template_vars=template_vars,
                ssl_context=ssl_context,
            )
            result = EmailDeliveryResult(
                success=True,
                recipient=clean_recipient_str,
                subject=resolved_subject,
                attachment_path=att_obj,
                error=None,
            )
        except Exception as exc:
            result = EmailDeliveryResult(
                success=False,
                recipient=clean_recipient_str,
                subject=resolved_subject,
                attachment_path=att_obj,
                error=exc,
            )

        if result_queue is not None:
            result_queue.put(result)
        if on_complete is not None:
            on_complete(result)

    thread = threading.Thread(
        target=_worker,
        name="smtp-send-worker",
        daemon=True,
    )
    thread.start()
    return thread

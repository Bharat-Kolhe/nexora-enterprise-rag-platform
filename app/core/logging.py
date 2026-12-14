from contextvars import ContextVar
import logging
import re
import sys
from typing import Any

try:
    from pythonjsonlogger.json import JsonFormatter
except ImportError:  # pragma: no cover - compatibility for python-json-logger < 3.x
    from pythonjsonlogger import jsonlogger

    JsonFormatter = jsonlogger.JsonFormatter

_request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")
_registered_secrets: set[str] = set()

REDACTED = "[REDACTED]"

_SENSITIVE_KEY_TOKENS = (
    "api_key",
    "apikey",
    "x-demo-key",
    "x_demo_key",
    "demo_key",
    "authorization",
    "auth_header",
    "password",
    "passwd",
    "secret",
    "token",
    "database_url",
    "dsn",
    "cookie",
    "set-cookie",
)

_BEARER_RE = re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9\-._~+/]+=*")
_URL_CREDS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:/\s]+:)([^@/\s]+)(@)")
_SK_KEY_RE = re.compile(r"\b(?:sk|or|qdr)-[A-Za-z0-9\-_]{8,}\b")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(x-demo-key|demo_api_key|openrouter_api_key|qdrant_api_key|api[_-]?key|authorization|password|secret|token)"
    r"(\s*[:=]\s*)(['\"]?)([^\s,'\";}]+)\3"
)


def get_request_id() -> str:
    """Return the correlation request ID for the active async context."""
    return _request_id_ctx.get()


def set_request_id(request_id: str) -> Any:
    """Set the correlation request ID and return the ContextVar reset token."""
    return _request_id_ctx.set(request_id)


def reset_request_id(token: Any) -> None:
    """Reset the correlation request ID using a ContextVar token."""
    _request_id_ctx.reset(token)


def register_redacted_secrets(*secrets: str | None) -> None:
    """Register literal runtime secret values so they are scrubbed from all logs."""
    for secret in secrets:
        if secret and len(secret.strip()) >= 4:
            _registered_secrets.add(secret.strip())


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(token in lowered for token in _SENSITIVE_KEY_TOKENS)


def redact_string(value: str) -> str:
    """Scrub secret patterns and registered secret literals from a string."""
    redacted = value
    for secret in _registered_secrets:
        if secret in redacted:
            redacted = redacted.replace(secret, REDACTED)
    redacted = _URL_CREDS_RE.sub(rf"\1{REDACTED}\3", redacted)
    redacted = _BEARER_RE.sub(rf"\1 {REDACTED}", redacted)
    redacted = _SK_KEY_RE.sub(REDACTED, redacted)
    redacted = _KV_SECRET_RE.sub(rf"\1\2{REDACTED}", redacted)
    return redacted


def redact_value(value: Any, key_hint: str | None = None) -> Any:
    """Recursively redact secrets in strings, mappings, and sequences."""
    if key_hint and _is_sensitive_key(key_hint):
        return REDACTED
    if isinstance(value, str):
        return redact_string(value)
    if isinstance(value, dict):
        return {k: redact_value(v, key_hint=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    return value


class SecretRedactingFilter(logging.Filter):
    """Attach request_id and scrub secrets from log records before emission."""

    _STANDARD_RECORD_ATTRS = frozenset(
        logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
    )

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id()

        if isinstance(record.msg, str):
            record.msg = redact_string(record.msg)
        else:
            record.msg = redact_value(record.msg)

        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_value(v, key_hint=str(k)) for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(redact_value(arg) for arg in record.args)
            else:
                record.args = redact_value(record.args)

        for attr_name in list(record.__dict__.keys()):
            if attr_name not in self._STANDARD_RECORD_ATTRS and attr_name != "request_id":
                record.__dict__[attr_name] = redact_value(
                    record.__dict__[attr_name], key_hint=attr_name
                )

        return True


def setup_logging(
    level: str = "INFO",
    *,
    secrets_to_redact: tuple[str | None, ...] = (),
) -> None:
    """Configure structured JSON logging with secret redaction."""
    register_redacted_secrets(*secrets_to_redact)

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    formatter = JsonFormatter(
        fmt="%(asctime)s %(levelname)s %(name)s %(request_id)s %(message)s",
        rename_fields={"asctime": "timestamp", "levelname": "level", "name": "logger"},
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(SecretRedactingFilter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(numeric_level)
    root_logger.addHandler(handler)

    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access", "sqlalchemy.engine"):
        ext_logger = logging.getLogger(logger_name)
        ext_logger.handlers.clear()
        ext_logger.propagate = True
        if logger_name == "uvicorn.access":
            # Access logging is emitted by RequestContextAndTimingMiddleware with request_id
            ext_logger.setLevel(logging.WARNING)

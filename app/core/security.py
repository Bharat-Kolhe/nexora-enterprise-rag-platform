from dataclasses import dataclass
import hashlib
import hmac
from pathlib import Path
import re

from fastapi import Depends, Header, Security
from fastapi.security import APIKeyHeader
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    PayloadTooLargeError,
    ServiceUnavailableError,
    ValidationError,
)

api_key_header = APIKeyHeader(name="X-Demo-Key", auto_error=False)
admin_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)
limiter = Limiter(key_func=get_remote_address)

_DEPARTMENT_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

_ALLOWED_MIME_BY_EXTENSION: dict[str, frozenset[str]] = {
    ".pdf": frozenset({"application/pdf", "application/x-pdf", "application/octet-stream"}),
    ".docx": frozenset(
        {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/zip",
            "application/octet-stream",
        }
    ),
    ".txt": frozenset({"text/plain", "application/octet-stream"}),
    ".md": frozenset({"text/markdown", "text/x-markdown", "text/plain", "application/octet-stream"}),
}


@dataclass(frozen=True, slots=True)
class AuthContext:
    """Authenticated request context and authorized department scope."""

    authenticated: bool
    department: str
    allowed_departments: tuple[str, ...]
    admin_authorized: bool = False


def require_demo_key(
    provided_key: str | None = Security(api_key_header),
    settings: Settings = Depends(get_settings),
) -> str:
    """Validate the X-Demo-Key header using constant-time comparison."""
    configured_secret = settings.demo_api_key.get_secret_value() if settings.demo_api_key else ""
    if not configured_secret:
        raise ServiceUnavailableError("Server authentication is not configured.")

    if not provided_key:
        raise AuthenticationError("Missing X-Demo-Key header.")

    is_valid = hmac.compare_digest(
        provided_key.encode("utf-8"),
        configured_secret.encode("utf-8"),
    )
    if not is_valid:
        raise AuthenticationError("Invalid X-Demo-Key header.")

    return "authenticated"


def is_admin_key_valid(provided_admin_key: str | None, settings: Settings) -> bool:
    """Return True if ADMIN_API_KEY is unset (fallback to demo auth) or matches X-Admin-Key."""
    configured_admin = settings.admin_api_key.get_secret_value() if settings.admin_api_key else ""
    if not configured_admin:
        return True
    if not provided_admin_key:
        return False
    return hmac.compare_digest(
        provided_admin_key.encode("utf-8"),
        configured_admin.encode("utf-8"),
    )


def get_department_scope(
    x_department: str | None = Header(default=None, alias="X-Department"),
    provided_admin_key: str | None = Security(admin_key_header),
    _auth_state: str = Depends(require_demo_key),
    settings: Settings = Depends(get_settings),
) -> AuthContext:
    """Resolve and enforce the caller's authorized department scope."""
    requested = (x_department or settings.default_department).strip().lower()
    if not _DEPARTMENT_PATTERN.match(requested):
        raise ValidationError("Invalid department identifier format.")

    if requested not in settings.allowed_departments:
        raise AuthorizationError(f"Department '{requested}' is not authorized.")

    return AuthContext(
        authenticated=True,
        department=requested,
        allowed_departments=(requested,),
        admin_authorized=is_admin_key_valid(provided_admin_key, settings),
    )


def require_admin_scope(
    auth: AuthContext = Depends(get_department_scope),
    settings: Settings = Depends(get_settings),
) -> AuthContext:
    """Require valid X-Admin-Key for mutating routes when ADMIN_API_KEY is configured."""
    if settings.admin_api_key and not auth.admin_authorized:
        raise AuthorizationError("Valid X-Admin-Key header is required for document write/delete operations.")
    return auth


def validate_upload_payload(
    *,
    filename: str | None,
    content_type: str | None,
    content: bytes,
    settings: Settings,
) -> tuple[str, str]:
    """
    Validate file extension, MIME type, byte size, and basic file signature.

    Returns (normalized_extension, sha256_hex).
    """
    if not filename or not filename.strip():
        raise ValidationError("Uploaded file must include a filename.")

    ext = Path(filename.strip()).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise ValidationError(
            f"Unsupported file extension '{ext or 'none'}'. "
            f"Allowed extensions: {', '.join(settings.allowed_extensions)}."
        )

    size = len(content)
    if size == 0:
        raise ValidationError("Uploaded file is empty.")
    if size > settings.max_upload_size_bytes:
        raise PayloadTooLargeError(
            f"File size ({size} bytes) exceeds maximum limit of "
            f"{settings.max_upload_size_bytes} bytes."
        )

    if content_type:
        normalized_mime = content_type.split(";")[0].strip().lower()
        allowed_mimes = _ALLOWED_MIME_BY_EXTENSION.get(ext, frozenset())
        if allowed_mimes and normalized_mime not in allowed_mimes:
            raise ValidationError(
                f"Content type '{normalized_mime}' is not valid for '{ext}' files."
            )

    if ext == ".pdf" and not content.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"%PDF-"):
        raise ValidationError("File content does not match a valid PDF header.")
    if ext == ".docx" and not content.startswith(b"PK\x03\x04"):
        raise ValidationError("File content does not match a valid DOCX archive header.")
    if ext in {".txt", ".md"}:
        if b"\x00" in content:
            raise ValidationError("Binary null bytes are not allowed in text/markdown files.")
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError("Text/markdown files must be valid UTF-8.") from exc

    sha256_hex = hashlib.sha256(content).hexdigest()
    return ext, sha256_hex

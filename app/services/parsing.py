from dataclasses import dataclass
import io
from pathlib import PurePosixPath
import re

import docx
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.config import Settings
from app.core.exceptions import ValidationError
from app.core.security import validate_upload_payload

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True, slots=True)
class ParsedSegment:
    """Extracted text segment retaining page or section metadata."""

    text: str
    page_number: int | None = None
    section_title: str | None = None


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Validated and parsed document payload."""

    filename: str
    file_type: str
    file_size: int
    sha256_hash: str
    segments: list[ParsedSegment]


def sanitize_filename(filename: str | None) -> str:
    """Strip any directory components from an uploaded filename."""
    if not filename:
        return ""
    cleaned = PurePosixPath(filename.replace("\\", "/")).name.strip()
    return cleaned


def normalize_text(text: str) -> str:
    """Normalize line endings and whitespace while preserving paragraph structure."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def validate_upload(
    *,
    filename: str | None,
    content_type: str | None,
    content: bytes,
    settings: Settings,
) -> tuple[str, str, str]:
    """
    Validate uploaded filename, extension, MIME type, size (<= 2 MB), and file signature.

    Returns (sanitized_filename, normalized_extension, sha256_hex).
    """
    safe_name = sanitize_filename(filename)
    ext, sha256_hex = validate_upload_payload(
        filename=safe_name,
        content_type=content_type,
        content=content,
        settings=settings,
    )
    return safe_name, ext, sha256_hex


def _parse_pdf(content: bytes) -> list[ParsedSegment]:
    try:
        reader = PdfReader(io.BytesIO(content))
    except PdfReadError as exc:
        raise ValidationError("Unable to parse PDF file.") from exc
    except Exception as exc:
        raise ValidationError("Corrupted or unreadable PDF file.") from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise ValidationError("Encrypted PDF files are not supported.") from exc
        if decrypted == 0:
            raise ValidationError("Password-protected PDF files are not supported.")

    segments: list[ParsedSegment] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_page_text = page.extract_text() or ""
        cleaned = normalize_text(raw_page_text)
        if cleaned:
            segments.append(ParsedSegment(text=cleaned, page_number=page_num))

    if not segments:
        raise ValidationError("PDF document contains no extractable text.")
    return segments


def _parse_docx(content: bytes) -> list[ParsedSegment]:
    try:
        document = docx.Document(io.BytesIO(content))
    except Exception as exc:
        raise ValidationError("Corrupted or unreadable DOCX file.") from exc

    segments: list[ParsedSegment] = []
    current_section: str | None = None
    buffer: list[str] = []

    def _flush_buffer() -> None:
        if not buffer:
            return
        combined = normalize_text("\n\n".join(buffer))
        buffer.clear()
        if combined:
            segments.append(ParsedSegment(text=combined, section_title=current_section))

    for paragraph in document.paragraphs:
        text = normalize_text(paragraph.text)
        if not text:
            continue
        style_name = (paragraph.style.name if paragraph.style else "") or ""
        if style_name.lower().startswith("heading"):
            _flush_buffer()
            current_section = text[:512]
        else:
            buffer.append(text)

    _flush_buffer()

    for table in document.tables:
        table_lines: list[str] = []
        for row in table.rows:
            cells = [normalize_text(cell.text) for cell in row.cells]
            non_empty_cells = [cell for cell in cells if cell]
            if non_empty_cells:
                table_lines.append(" | ".join(non_empty_cells))
        if table_lines:
            table_text = normalize_text("\n".join(table_lines))
            if table_text:
                segments.append(ParsedSegment(text=table_text, section_title=current_section))

    if not segments:
        raise ValidationError("DOCX document contains no extractable text.")
    return segments


def _parse_txt(content: bytes) -> list[ParsedSegment]:
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationError("TXT file must be valid UTF-8.") from exc

    cleaned = normalize_text(decoded)
    if not cleaned:
        raise ValidationError("TXT document contains no extractable text.")
    return [ParsedSegment(text=cleaned)]


def _parse_markdown(content: bytes) -> list[ParsedSegment]:
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationError("Markdown file must be valid UTF-8.") from exc

    normalized = decoded.replace("\r\n", "\n").replace("\r", "\n")
    segments: list[ParsedSegment] = []
    current_section: str | None = None
    buffer: list[str] = []
    in_code_fence = False

    def _flush() -> None:
        if not buffer:
            return
        body = normalize_text("\n".join(buffer))
        buffer.clear()
        if body:
            segments.append(ParsedSegment(text=body, section_title=current_section))

    for line in normalized.split("\n"):
        if _FENCE_RE.match(line):
            in_code_fence = not in_code_fence
            buffer.append(line)
            continue

        if not in_code_fence:
            heading_match = _MD_HEADING_RE.match(line.strip())
            if heading_match:
                _flush()
                current_section = normalize_text(heading_match.group(2))[:512] or None
                continue

        buffer.append(line)

    _flush()

    if not segments:
        raise ValidationError("Markdown document contains no extractable text.")
    return segments


def extract_segments(*, ext: str, content: bytes) -> list[ParsedSegment]:
    """Extract normalized text segments with page/section metadata based on file type."""
    normalized_ext = ext.lower()
    if normalized_ext == ".pdf":
        return _parse_pdf(content)
    if normalized_ext == ".docx":
        return _parse_docx(content)
    if normalized_ext == ".txt":
        return _parse_txt(content)
    if normalized_ext == ".md":
        return _parse_markdown(content)
    raise ValidationError(f"Unsupported file extension '{ext}'.")


def parse_document(
    *,
    filename: str | None,
    content_type: str | None,
    content: bytes,
    settings: Settings,
) -> ParsedDocument:
    """Validate and parse an uploaded document into normalized segments."""
    safe_name, ext, sha256_hex = validate_upload(
        filename=filename,
        content_type=content_type,
        content=content,
        settings=settings,
    )
    segments = extract_segments(ext=ext, content=content)
    return ParsedDocument(
        filename=safe_name,
        file_type=ext,
        file_size=len(content),
        sha256_hash=sha256_hex,
        segments=segments,
    )

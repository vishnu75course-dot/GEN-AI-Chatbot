"""PDF loading and validation for Stage 4 document processing.

This module is UI-independent. It validates the upload, writes a safely named
temporary file, loads pages with LangChain's ``PyPDFLoader`` and returns typed
``Document`` objects with source/page metadata.

No embeddings or vector-store code lives here.
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError, PdfStreamError

from config import UPLOAD_DIR

PDF_MAGIC = b"%PDF-"
DEFAULT_FILENAME = "document.pdf"
MAX_FILENAME_LENGTH = 120

logger = logging.getLogger(__name__)


class DocumentProcessingError(ValueError):
    """Base class for friendly, user-facing PDF processing errors."""


class InvalidPDFError(DocumentProcessingError):
    """The upload is not a PDF or has an unsupported filename."""


class EmptyPDFError(DocumentProcessingError):
    """The PDF has no pages or no extractable text."""


class ScannedPDFError(EmptyPDFError):
    """The PDF contains images but no extractable text and needs OCR."""


class CorruptedPDFError(DocumentProcessingError):
    """The PDF could not be parsed because it is damaged."""


class PasswordProtectedPDFError(DocumentProcessingError):
    """The PDF is encrypted and needs a password."""


class FileTooLargeError(DocumentProcessingError):
    """The uploaded file exceeds the configured size limit."""


@dataclass(frozen=True)
class LoadedPDF:
    """Result of loading one PDF file."""

    filename: str
    page_count: int
    documents: list[Document]
    text: str


def sanitize_filename(filename: str | None) -> str:
    """Return a safe display/storage filename with no path components.

    The temporary file also receives a UUID prefix, so names such as ``CON`` on
    Windows cannot collide with reserved device names.
    """
    raw = Path(str(filename or "")).name
    raw = "".join(
        char for char in raw if char.isprintable() and char not in "\x00\r\n\t"
    ).strip()
    raw = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)
    raw = raw.strip(" ._-") or DEFAULT_FILENAME

    if len(raw) > MAX_FILENAME_LENGTH:
        suffix = Path(raw).suffix or ".pdf"
        stem_limit = max(1, MAX_FILENAME_LENGTH - len(suffix))
        raw = f"{Path(raw).stem[:stem_limit]}{suffix}"
    return raw


def validate_pdf_upload(
    file_bytes: bytes | bytearray | memoryview,
    filename: str | None,
    *,
    max_bytes: int,
) -> bytes:
    """Validate size, extension and PDF magic bytes; return normalised bytes."""
    if not isinstance(file_bytes, (bytes, bytearray, memoryview)):
        raise InvalidPDFError("The uploaded file could not be read as bytes.")
    data = bytes(file_bytes)

    if not data:
        raise EmptyPDFError("The uploaded PDF is empty.")
    if len(data) > max_bytes:
        raise FileTooLargeError(
            f"The file is too large. The limit is {max_bytes // (1024 * 1024)} MB."
        )
    if not filename or not str(filename).lower().endswith(".pdf"):
        raise InvalidPDFError("Only PDF files (.pdf) are supported.")
    if not data.startswith(PDF_MAGIC):
        raise InvalidPDFError("The uploaded file is not a valid PDF.")
    return data


def _load_with_pypdf(
    temp_path: Path,
    *,
    loader_cls: Any | None = None,
) -> list[Document]:
    loader = (loader_cls or PyPDFLoader)(str(temp_path))
    try:
        return list(loader.load())
    except FileNotDecryptedError as exc:
        raise PasswordProtectedPDFError(
            "The PDF is password-protected. Remove the password and try again."
        ) from exc
    except (PdfReadError, PdfStreamError) as exc:
        message = str(exc).lower()
        if "decrypt" in message or "password" in message or "encrypted" in message:
            raise PasswordProtectedPDFError(
                "The PDF is password-protected. Remove the password and try again."
            ) from exc
        raise CorruptedPDFError(
            "The PDF appears to be corrupted or unreadable."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        message = str(exc).lower()
        if "decrypt" in message or "password" in message or "encrypted" in message:
            raise PasswordProtectedPDFError(
                "The PDF is password-protected. Remove the password and try again."
            ) from exc
        raise CorruptedPDFError(
            "The PDF could not be read. It may be corrupted."
        ) from exc


def _count_page_images(temp_path: Path) -> int:
    """Count embedded page images without extracting or OCR-ing them.

    A textless PDF with at least one image is almost certainly a scanned or
    image-only document. Counting images lets us give a more useful message
    without claiming that OCR is available.
    """
    try:
        reader = PdfReader(str(temp_path))
    except Exception:  # noqa: BLE001
        return 0

    image_count = 0
    for page in reader.pages:
        try:
            image_count += len(page.images)
        except Exception:  # noqa: BLE001
            continue
    return image_count


def load_pdf(
    file_bytes: bytes | bytearray | memoryview,
    filename: str | None,
    *,
    max_bytes: int,
    loader_cls: Any | None = None,
) -> LoadedPDF:
    """Validate, load and extract text from a PDF.

    The caller receives one LangChain ``Document`` per page, with ``source`` set
    to the safe original filename and both zero-based ``page`` and one-based
    ``page_number`` metadata.
    """
    data = validate_pdf_upload(file_bytes, filename, max_bytes=max_bytes)
    safe_filename = sanitize_filename(filename)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{safe_filename}"

    try:
        temp_path.write_bytes(data)
        pages = _load_with_pypdf(temp_path, loader_cls=loader_cls)
        if not pages:
            raise EmptyPDFError("The PDF contained no readable pages.")

        for index, page in enumerate(pages):
            page.metadata["source"] = safe_filename
            page_value = page.metadata.get("page")
            if not isinstance(page_value, int):
                page_value = index
            page.metadata["page"] = page_value
            page.metadata["page_number"] = page_value + 1
            page.metadata.setdefault("total_pages", len(pages))

        text = "\n\n".join(page.page_content for page in pages).strip()
        if not text:
            image_count = _count_page_images(temp_path)
            if image_count:
                logger.warning(
                    "PDF %s has no extractable text but contains %d embedded "
                    "image(s); this PDF requires OCR.",
                    safe_filename,
                    image_count,
                )
                image_word = "image" if image_count == 1 else "images"
                raise ScannedPDFError(
                    "This PDF contains no extractable text and appears to be a "
                    f"scanned or image-only document ({image_count} embedded "
                    f"{image_word}). OCR is not supported by this app; upload a "
                    "text-based PDF or run OCR separately."
                )
            raise EmptyPDFError(
                "The PDF contains no extractable text. It may use unsupported "
                "fonts, contain only empty pages, or be an image-only PDF."
            )

        return LoadedPDF(
            filename=safe_filename,
            page_count=len(pages),
            documents=pages,
            text=text,
        )
    finally:
        temp_path.unlink(missing_ok=True)

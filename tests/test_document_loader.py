"""Tests for UI-independent PDF validation, loading and metadata."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rag.document_loader as document_loader
from rag.document_loader import (
    CorruptedPDFError,
    DEFAULT_FILENAME,
    EmptyPDFError,
    FileTooLargeError,
    InvalidPDFError,
    PasswordProtectedPDFError,
    ScannedPDFError,
    load_pdf,
    sanitize_filename,
)


@pytest.fixture
def upload_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(document_loader, "UPLOAD_DIR", tmp_path)
    return tmp_path


def test_sanitize_filename_removes_paths_and_unsafe_characters():
    assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_filename("my report<script>.pdf") == "my_report_script_.pdf"
    assert sanitize_filename("") == DEFAULT_FILENAME
    assert sanitize_filename("...") == DEFAULT_FILENAME
    assert len(sanitize_filename("a" * 300 + ".pdf")) <= 120


def test_load_pdf_extracts_pages_and_metadata(upload_dir, text_pdf_bytes):
    pdf = text_pdf_bytes(["First page content.", "Second page content."])

    loaded = load_pdf(pdf, "lecture notes.pdf", max_bytes=10_000_000)

    assert loaded.filename == "lecture_notes.pdf"
    assert loaded.page_count == 2
    assert "First page content." in loaded.text
    assert "Second page content." in loaded.text
    assert [page.metadata["page"] for page in loaded.documents] == [0, 1]
    assert [page.metadata["page_number"] for page in loaded.documents] == [1, 2]
    assert all(
        page.metadata["source"] == "lecture_notes.pdf"
        for page in loaded.documents
    )
    assert not any(upload_dir.iterdir()), "temporary file should be deleted"


def test_load_pdf_strips_path_components_from_filename(
    upload_dir, text_pdf_bytes
):
    loaded = load_pdf(
        text_pdf_bytes(["Safe page."]),
        "../../secret/notes.pdf",
        max_bytes=10_000_000,
    )

    assert loaded.filename == "notes.pdf"
    assert loaded.documents[0].metadata["source"] == "notes.pdf"


def test_load_pdf_rejects_non_pdf_extension(upload_dir, text_pdf_bytes):
    with pytest.raises(InvalidPDFError, match="Only PDF"):
        load_pdf(
            text_pdf_bytes(["Page."]),
            "notes.txt",
            max_bytes=10_000_000,
        )


def test_load_pdf_rejects_invalid_magic_bytes(upload_dir):
    with pytest.raises(InvalidPDFError, match="not a valid PDF"):
        load_pdf(b"not a pdf", "notes.pdf", max_bytes=10_000_000)


def test_load_pdf_rejects_empty_upload(upload_dir):
    with pytest.raises(EmptyPDFError, match="empty"):
        load_pdf(b"", "notes.pdf", max_bytes=10_000_000)


def test_load_pdf_rejects_files_over_limit(upload_dir, text_pdf_bytes):
    with pytest.raises(FileTooLargeError, match="too large"):
        load_pdf(
            text_pdf_bytes(["Page."]),
            "notes.pdf",
            max_bytes=10,
        )


def test_load_pdf_rejects_blank_pdf(upload_dir, blank_pdf_bytes):
    with pytest.raises(EmptyPDFError, match="no extractable text"):
        load_pdf(blank_pdf_bytes, "blank.pdf", max_bytes=10_000_000)

    assert not any(upload_dir.iterdir())


def test_load_pdf_identifies_scanned_image_only_pdf(
    upload_dir, blank_pdf_bytes, monkeypatch
):
    monkeypatch.setattr(
        document_loader, "_count_page_images", lambda temp_path: 1
    )

    with pytest.raises(ScannedPDFError, match="OCR is not supported"):
        load_pdf(blank_pdf_bytes, "scanned.pdf", max_bytes=10_000_000)

    assert not any(upload_dir.iterdir())


def test_load_pdf_rejects_corrupted_pdf(upload_dir, corrupted_pdf_bytes):
    with pytest.raises(CorruptedPDFError, match="corrupted|unreadable"):
        load_pdf(corrupted_pdf_bytes, "broken.pdf", max_bytes=10_000_000)

    assert not any(upload_dir.iterdir())


def test_load_pdf_rejects_password_protected_pdf(
    upload_dir, encrypted_pdf_bytes
):
    with pytest.raises(PasswordProtectedPDFError, match="password-protected"):
        load_pdf(encrypted_pdf_bytes, "locked.pdf", max_bytes=10_000_000)

    assert not any(upload_dir.iterdir())

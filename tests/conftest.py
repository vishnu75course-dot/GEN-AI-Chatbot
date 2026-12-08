"""Shared test fixtures: tiny, dependency-free PDF builders.

The generated PDFs are intentionally minimal but structurally valid (catalog,
page tree, content streams, font and xref), which lets ``PyPDFLoader`` and
``pypdf`` exercise the real parsing path without network access.
"""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _escape_pdf_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def build_text_pdf(pages: list[str]) -> bytes:
    """Return a valid multi-page PDF containing the supplied page texts."""
    if not pages:
        pages = [""]

    page_count = len(pages)
    font_number = 3 + 2 * page_count
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        (
            f"<< /Type /Pages /Kids ["
            + " ".join(f"{3 + index * 2} 0 R" for index in range(page_count))
            + f"] /Count {page_count} >>"
        ).encode("ascii"),
    ]

    for index, page_text in enumerate(pages):
        page_number = 3 + index * 2
        content_number = page_number + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_number} 0 R >> >> "
                f"/Contents {content_number} 0 R >>"
            ).encode("ascii")
        )
        stream = (
            f"BT /F1 12 Tf 72 720 Td ({_escape_pdf_text(page_text)}) Tj ET"
        ).encode("latin-1", "replace")
        objects.append(
            b"<< /Length "
            + str(len(stream)).encode("ascii")
            + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        )

    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode("ascii")
        output += body + b"\nendobj\n"

    xref_position = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    output += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        output += f"{offset:010d} 00000 n \n".encode("ascii")
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF\n"
    ).encode("ascii")
    return bytes(output)


@pytest.fixture
def text_pdf_bytes():
    """Factory fixture: ``text_pdf_bytes(["page one", "page two"])``."""
    return build_text_pdf


@pytest.fixture
def blank_pdf_bytes() -> bytes:
    return build_text_pdf([""])


@pytest.fixture
def corrupted_pdf_bytes() -> bytes:
    return b"%PDF-1.4\n%%EOF\n"


@pytest.fixture
def encrypted_pdf_bytes() -> bytes:
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(BytesIO(build_text_pdf(["Secret page text."])))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt("secret-password")
    output = BytesIO()
    writer.write(output)
    return output.getvalue()

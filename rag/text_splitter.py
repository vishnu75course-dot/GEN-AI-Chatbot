"""Text splitting for PDF processing.

The splitter is deliberately separate from loading and from the UI so chunking
can be tested and tuned independently.

Stage 7 enhancements:
- Configurable separator strategy (defaulting to ``DEFAULT_SEPARATORS``).
- Exact duplicate chunk removal while preserving page metadata and chunk order.
- Deterministic ``document_id`` metadata when not already provided.
"""

from __future__ import annotations

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .document_loader import DocumentProcessingError

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class ChunkingError(DocumentProcessingError):
    """Raised when chunk settings are invalid or no chunks can be produced."""


def build_text_splitter(
    *,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str] | None = None,
) -> RecursiveCharacterTextSplitter:
    """Build a validated ``RecursiveCharacterTextSplitter``.

    Args:
        chunk_size: Maximum characters per chunk (must be > 0).
        chunk_overlap: Overlapping characters between adjacent chunks (>= 0 and
            smaller than ``chunk_size``).
        separators: Optional ordered list of separator strings. Defaults to
            ``DEFAULT_SEPARATORS`` (paragraphs, lines, sentences, words, chars).
    """
    try:
        size = int(chunk_size)
        overlap = int(chunk_overlap)
    except (TypeError, ValueError) as exc:
        raise ChunkingError(
            "chunk_size and chunk_overlap must be whole numbers."
        ) from exc

    if size <= 0:
        raise ChunkingError("chunk_size must be greater than zero.")
    if overlap < 0:
        raise ChunkingError("chunk_overlap cannot be negative.")
    if overlap >= size:
        raise ChunkingError("chunk_overlap must be smaller than chunk_size.")

    active_separators = DEFAULT_SEPARATORS if separators is None else list(separators)
    if not active_separators or not all(isinstance(s, str) for s in active_separators):
        raise ChunkingError("separators must be a non-empty list of strings.")

    return RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=active_separators,
    )


def _stable_document_id(filename: str) -> str:
    digest = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:12]
    return f"doc_{digest}"


def split_documents(
    pages: list[Document],
    *,
    filename: str,
    session_id: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str] | None = None,
    deduplicate: bool = True,
) -> list[Document]:
    """Split page documents and attach source/page/chunk/document_id metadata.

    ``RecursiveCharacterTextSplitter.split_documents`` copies each page's
    metadata onto its chunks. We normalise ``source`` to the safe uploaded
    filename, preserve ``page``/``page_number``, attach a stable ``document_id``,
    optionally remove exact duplicate chunks, and assign sequential ``chunk``
    indices.
    """
    if not pages:
        raise ChunkingError("No pages were supplied for text splitting.")

    splitter = build_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
    )
    raw_chunks = splitter.split_documents(pages)
    if not raw_chunks:
        raise ChunkingError("No text chunks were produced from the PDF.")

    chunks: list[Document] = []
    seen_texts: set[str] = set()
    default_doc_id = _stable_document_id(filename)

    for chunk in raw_chunks:
        content = chunk.page_content or ""
        normalized = " ".join(content.split())
        if not normalized:
            continue
        if deduplicate:
            if normalized in seen_texts:
                continue
            seen_texts.add(normalized)

        page_value = chunk.metadata.get("page")
        if not isinstance(page_value, int):
            page_value = None
        page_number = chunk.metadata.get("page_number")
        if not isinstance(page_number, int) and page_value is not None:
            page_number = page_value + 1

        chunk.metadata.update(
            {
                "source": filename,
                "session_id": session_id,
                "chunk": len(chunks),
                "document_id": chunk.metadata.get("document_id") or default_doc_id,
            }
        )
        if page_number is not None:
            chunk.metadata["page_number"] = page_number

        chunks.append(chunk)

    if not chunks:
        raise ChunkingError("No text chunks were produced from the PDF.")

    return chunks

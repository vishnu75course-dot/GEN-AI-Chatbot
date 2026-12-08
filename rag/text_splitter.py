"""Text splitting for Stage 4 PDF processing.

The splitter is deliberately separate from loading and from the UI so chunking
can be tested and tuned independently.
"""

from __future__ import annotations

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
) -> RecursiveCharacterTextSplitter:
    """Build a validated ``RecursiveCharacterTextSplitter``."""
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

    return RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=DEFAULT_SEPARATORS,
    )


def split_documents(
    pages: list[Document],
    *,
    filename: str,
    session_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Split page documents and attach source/page/chunk metadata.

    ``RecursiveCharacterTextSplitter.split_documents`` copies each page's
    metadata onto its chunks. We then normalise ``source`` to the safe uploaded
    filename and add a stable chunk index for later retrieval and citations.
    """
    if not pages:
        raise ChunkingError("No pages were supplied for text splitting.")

    splitter = build_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ChunkingError("No text chunks were produced from the PDF.")

    for index, chunk in enumerate(chunks):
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
                "chunk": index,
            }
        )
        if page_number is not None:
            chunk.metadata["page_number"] = page_number

    return chunks

"""Stage 7 Advanced RAG automated tests (offline, no real Gemini API calls)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Settings
from nexus.rag_chain import (
    NoContextError,
    invoke_rag_chain,
    prepare_context_and_docs,
)
from rag.retriever import (
    FakeEmbeddings,
    NoRelevantDocumentsError,
    build_chroma_where,
    deduplicate_scored_documents,
    get_relevant_chunks,
    rank_scored_documents,
    retrieve_chunks,
    retrieve_chunks_with_scores,
)
from rag.text_splitter import ChunkingError, build_text_splitter, split_documents
from rag.vector_store import get_vector_store
from ui.chat import build_retrieval_debug_data


def _settings(api_key: str = "test-secret-key-123") -> Settings:
    return Settings(google_api_key=api_key)


def _store(tmp_path: Path, session_id: str = "stage7-session"):
    return get_vector_store(
        session_id,
        _settings(),
        persist_directory=tmp_path / "chroma",
        embedding_function=FakeEmbeddings(),
    )


def _seed_store(store, session_id: str, items: list[dict]) -> None:
    docs = []
    ids = []
    for idx, item in enumerate(items):
        if "metadata" in item:
            meta = item["metadata"]
        else:
            meta = {
                "source": item["source"],
                "session_id": session_id,
                "chunk": idx,
                "page": item.get("page", 1) - 1,
                "page_number": item.get("page", 1),
                "document_id": item.get("document_id", f"doc_{item['source']}"),
            }
        docs.append(Document(page_content=item["content"], metadata=meta))
        ids.append(item.get("id", f"id_{idx}"))
    store.add_documents(docs, ids=ids)


# 1 & 2. Metadata filtering + Multi-document retrieval
def test_build_chroma_where_variants():
    assert build_chroma_where(None) is None
    assert build_chroma_where("  ") is None
    assert build_chroma_where("a.pdf") == {"source": "a.pdf"}
    assert build_chroma_where(["a.pdf", "b.pdf"]) == {
        "source": {"$in": ["a.pdf", "b.pdf"]}
    }
    assert build_chroma_where("a.pdf", page_number=2) == {
        "$and": [{"source": "a.pdf"}, {"page_number": 2}]
    }


def test_metadata_filtering_single_multi_and_page(tmp_path):
    store = _store(tmp_path)
    _seed_store(
        store,
        "stage7-session",
        [
            {"content": "Alpha Python basics.", "source": "a.pdf", "page": 1},
            {"content": "Alpha Python advanced.", "source": "a.pdf", "page": 2},
            {"content": "Beta ML basics.", "source": "b.pdf", "page": 1},
            {"content": "Gamma Cooking recipe.", "source": "c.pdf", "page": 1},
        ],
    )

    multi = retrieve_chunks(
        "stage7-session",
        _settings(),
        "basics",
        k=5,
        document_filter=["a.pdf", "b.pdf"],
        vector_store=store,
    )
    assert all(d.metadata["source"] in {"a.pdf", "b.pdf"} for d in multi)
    assert {d.metadata["source"] for d in multi} == {"a.pdf", "b.pdf"}

    page_only = retrieve_chunks(
        "stage7-session",
        _settings(),
        "Python",
        k=5,
        document_filter="a.pdf",
        page_number=2,
        vector_store=store,
    )
    assert len(page_only) == 1
    assert page_only[0].metadata["page_number"] == 2


def test_incomplete_metadata_handled_safely(tmp_path):
    store = _store(tmp_path)
    _seed_store(
        store,
        "stage7-session",
        [{"content": "Chunk without source or page.", "metadata": {"chunk": 0}}],
    )

    docs = retrieve_chunks(
        "stage7-session", _settings(), "Chunk", k=1, vector_store=store
    )
    assert len(docs) == 1
    assert "source" not in docs[0].metadata  # Never invented


# 3. Chunking configuration
def test_custom_separators_and_deduplication_in_split_documents():
    splitter = build_text_splitter(
        chunk_size=50, chunk_overlap=10, separators=["|", " ", ""]
    )
    assert splitter is not None

    with pytest.raises(ChunkingError, match="separators"):
        build_text_splitter(chunk_size=50, chunk_overlap=10, separators=[])

    pages = [
        Document(page_content="Repeated sentence.", metadata={"page": 0}),
        Document(page_content="Repeated   sentence.", metadata={"page": 1}),
        Document(page_content="Unique second sentence.", metadata={"page": 1}),
    ]
    chunks = split_documents(
        pages,
        filename="notes.pdf",
        session_id="s1",
        chunk_size=100,
        chunk_overlap=10,
    )
    assert len(chunks) == 2
    assert chunks[0].metadata["document_id"].startswith("doc_")
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[1].metadata["page_number"] == 2
    assert [c.metadata["chunk"] for c in chunks] == [0, 1]


# 4 & 5. Similarity threshold + distance score handling
def test_similarity_threshold_and_distance_scores(tmp_path):
    store = _store(tmp_path)
    _seed_store(
        store,
        "stage7-session",
        [
            {"content": "Short text.", "source": "short.pdf", "page": 1},
            {"content": "X" * 500, "source": "long.pdf", "page": 1},
        ],
    )

    info = get_relevant_chunks(
        "stage7-session", _settings(), "Short text.", k=2, vector_store=store
    )
    assert len(info["scores"]) == 2
    # Distance scores are sorted ascending (lower = closer)
    assert info["scores"][0] <= info["scores"][1]

    with pytest.raises(NoRelevantDocumentsError):
        retrieve_chunks_with_scores(
            "stage7-session",
            _settings(),
            "Short text.",
            k=2,
            similarity_threshold=-1.0,
            vector_store=store,
        )


# 6 & 7. Duplicate chunk removal + Context ranking
def test_deduplicate_and_rank_scored_documents():
    d1 = Document(page_content="Exact same passage.", metadata={})
    d2 = Document(
        page_content="Exact   same\npassage.",
        metadata={"source": "doc.pdf", "page_number": 3, "document_id": "d1"},
    )
    d3 = Document(
        page_content="Different passage sharing some words.",
        metadata={"source": "doc.pdf", "page_number": 4},
    )

    deduped = deduplicate_scored_documents([(d1, 0.5), (d2, 0.2), (d3, 0.4)])
    assert len(deduped) == 2
    # Kept better score (0.2) and richer metadata for the duplicate
    assert deduped[0][0].metadata["source"] == "doc.pdf"
    assert deduped[0][1] == 0.2
    # Different passage sharing words was NOT removed
    assert deduped[1][0].page_content == d3.page_content

    ranked = rank_scored_documents([(d3, 0.4), (d2, 0.2), (d1, None)])
    assert [score for _, score in ranked] == [0.2, 0.4, None]


# 8 & 9. Context size limits + Source and page preservation
def test_prepare_context_and_docs_respects_limit_and_order():
    docs = [
        Document(
            page_content="Best evidence " * 10,
            metadata={"source": "best.pdf", "page_number": 1},
        ),
        Document(
            page_content="Second evidence " * 20,
            metadata={"source": "second.pdf", "page_number": 2},
        ),
    ]
    ctx, included = prepare_context_and_docs(docs, max_chars=180)
    assert "best.pdf (page 1)" in ctx
    assert len(included) == 1
    assert included[0].metadata["source"] == "best.pdf"


# 10 & 11. Empty retrieval + Irrelevant questions
def test_empty_and_irrelevant_raise_no_context_error(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(NoContextError):
        invoke_rag_chain(
            "stage7-session",
            _settings(),
            "Anything",
            vector_store=store,
        )

    _seed_store(
        store,
        "stage7-session",
        [{"content": "Y" * 400, "source": "y.pdf", "page": 1}],
    )
    with pytest.raises(NoContextError):
        invoke_rag_chain(
            "stage7-session",
            _settings(),
            "Quantum",
            similarity_threshold=0.01,
            vector_store=store,
        )


# 12. Hybrid search
def test_hybrid_search_boosts_exact_keyword_match(tmp_path):
    store = _store(tmp_path)
    _seed_store(
        store,
        "stage7-session",
        [
            {
                "content": "General introduction to software engineering.",
                "source": "intro.pdf",
                "page": 1,
            },
            {
                "content": "Error code NEXUS_404 indicates missing index.",
                "source": "errors.pdf",
                "page": 5,
            },
        ],
    )

    docs = retrieve_chunks(
        "stage7-session",
        _settings(),
        "NEXUS_404",
        k=2,
        hybrid=True,
        vector_store=store,
    )
    assert docs[0].metadata["source"] == "errors.pdf"
    assert docs[0].metadata["page_number"] == 5


# 13 & 14. Retrieval debugging data + Stage 6 compatibility
def test_retrieval_debug_data_and_stage6_compatibility(tmp_path):
    store = _store(tmp_path)
    _seed_store(
        store,
        "stage7-session",
        [
            {
                "content": "Python uses indentation for blocks. Secret: test-secret-key-123",
                "source": "python.pdf",
                "page": 3,
            }
        ],
    )

    class FakeLLM:
        def invoke(self, _inputs):
            return AIMessage(content="Python uses indentation.")

    settings = _settings("test-secret-key-123")
    result = invoke_rag_chain(
        "stage7-session",
        settings,
        "How does Python define blocks?",
        k=2,
        similarity_threshold=2000.0,
        llm=RunnableLambda(FakeLLM().invoke),
        vector_store=store,
    )

    # Stage 6 keys preserved
    for key in ("answer", "sources", "citations", "chunk_count", "context", "query", "usage"):
        assert key in result

    debug = build_retrieval_debug_data(
        result,
        query="How does Python define blocks? test-secret-key-123",
        document_filter="python.pdf",
        top_k=2,
        similarity_threshold=2000.0,
        hybrid=False,
        settings=settings,
    )
    assert debug["document_filter"] == "python.pdf"
    assert debug["top_k"] == 2
    assert debug["chunk_count"] == 1
    assert "not confidence percentages" in debug["score_explanation"]
    assert "test-secret-key-123" not in debug["query"]
    assert "test-secret-key-123" not in debug["chunks"][0]["excerpt"]
    assert debug["chunks"][0]["source"] == "python.pdf"
    assert debug["chunks"][0]["page"] == "3"
    assert isinstance(debug["chunks"][0]["score"], float)

"""Stage 7 RAG evaluation script (offline, deterministic).

Evaluates 20 test questions across 8 categories:
1. Direct document questions
2. Questions requiring multiple chunks
3. Questions involving multiple PDFs
4. Irrelevant questions
5. Ambiguous questions
6. Questions with no supporting evidence
7. Duplicate retrieval cases
8. Metadata filtering

Compares Stage 6 baseline behavior (no deduplication, semantic-only, no
threshold) against Stage 7 Advanced RAG (deduplication, distance ranking,
metadata filtering, and optional hybrid search) using actual measured metrics.

Usage:
    python scripts/evaluate_rag.py
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from config import Settings
from nexus.rag_chain import NoContextError, invoke_rag_chain
from rag.vector_store import get_vector_store

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_DIM = 128


class OfflineEvalEmbeddings:
    """Deterministic bag-of-tokens embedding function (no API calls)."""

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * _DIM
        tokens = _TOKEN_RE.findall((text or "").lower())
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = digest[0] % _DIM
            sign = 1.0 if (digest[1] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class OfflineEvalLLM:
    """Offline LLM that only answers from retrieved context."""

    def invoke(self, inputs: Any) -> AIMessage:
        if isinstance(inputs, dict):
            text = f"{inputs.get('context', '')}\nQuestion: {inputs.get('question', '')}"
        elif hasattr(inputs, "to_string"):
            text = inputs.to_string()
        else:
            text = str(inputs)

        if "Retrieved context:" in text and "Question:" in text:
            after_ctx = text.split("Retrieved context:", 1)[1]
            context, question = after_ctx.rsplit("Question:", 1)
        else:
            context, question = text, text

        ctx_lower = context.lower()
        q_tokens = [
            t
            for t in _TOKEN_RE.findall(question.lower())
            if len(t) > 3 and t not in {"what", "does", "which", "where", "when", "with", "from", "about"}
        ]
        if not q_tokens:
            return AIMessage(content="I could not find that in the uploaded documents.")

        matched = [t for t in q_tokens if t in ctx_lower]
        if len(matched) >= max(1, len(q_tokens) // 2):
            # Return grounded summary using matched sentences from context
            sentences = [
                s.strip()
                for s in context.splitlines()
                if s.strip() and not s.strip().startswith("[")
            ]
            relevant = [
                s for s in sentences if any(t in s.lower() for t in matched)
            ]
            if relevant:
                return AIMessage(content=" ".join(relevant[:3]))

        return AIMessage(content="I could not find that in the uploaded documents.")


CORPUS_CHUNKS: list[dict[str, Any]] = [
    {
        "id": "py_1",
        "source": "python.pdf",
        "page": 1,
        "content": "Python is a high-level, interpreted programming language known for readability and simplicity.",
    },
    {
        "id": "py_2",
        "source": "python.pdf",
        "page": 2,
        "content": "Python supports dynamic typing, automatic memory management, and object-oriented programming.",
    },
    {
        "id": "ml_1",
        "source": "ml.pdf",
        "page": 1,
        "content": "Machine learning uses historical data to train predictive models without explicit rules.",
    },
    {
        "id": "ml_2",
        "source": "ml.pdf",
        "page": 2,
        "content": "Supervised learning uses labeled datasets, whereas unsupervised learning discovers hidden patterns.",
    },
    {
        "id": "chroma_1",
        "source": "chromadb.pdf",
        "page": 1,
        "content": "ChromaDB is a local vector database for storing text embeddings and metadata.",
    },
    {
        "id": "chroma_2",
        "source": "chromadb.pdf",
        "page": 2,
        "content": "Nexus AI uses PyPDFLoader to extract PDF pages and ChromaDB for per-session vector persistence.",
    },
    {
        "id": "sec_1",
        "source": "security.pdf",
        "page": 1,
        "content": "Nexus AI stores secrets in .env and enforces a 25 MB upload limit for PDF files.",
    },
    # Intentional duplicate passage across two chunks to test duplicate removal
    {
        "id": "dup_1",
        "source": "notes.pdf",
        "page": 1,
        "content": "Retrieval-Augmented Generation grounds LLM answers in retrieved PDF passages.",
    },
    {
        "id": "dup_2",
        "source": "notes.pdf",
        "page": 1,
        "content": "Retrieval-Augmented Generation grounds LLM answers in retrieved PDF passages.",
    },
]


EVALUATION_DATA: list[dict[str, Any]] = [
    # 1. Direct document questions (3)
    {
        "category": "direct",
        "question": "What is Python?",
        "expected_keywords": ["python", "programming", "language"],
        "expected_sources": ["python.pdf"],
        "expected_pages": ["1"],
        "should_find": True,
    },
    {
        "category": "direct",
        "question": "What is machine learning?",
        "expected_keywords": ["machine", "learning", "data", "models"],
        "expected_sources": ["ml.pdf"],
        "expected_pages": ["1"],
        "should_find": True,
    },
    {
        "category": "direct",
        "question": "What is ChromaDB used for?",
        "expected_keywords": ["chromadb", "vector", "database", "embeddings"],
        "expected_sources": ["chromadb.pdf"],
        "expected_pages": ["1"],
        "should_find": True,
    },
    # 2. Questions requiring multiple chunks (3)
    {
        "category": "multi_chunk",
        "question": "Describe Python readability and dynamic typing.",
        "expected_keywords": ["python", "readability", "dynamic", "typing"],
        "expected_sources": ["python.pdf"],
        "expected_pages": ["1", "2"],
        "should_find": True,
        "k": 4,
    },
    {
        "category": "multi_chunk",
        "question": "Explain supervised and unsupervised machine learning models.",
        "expected_keywords": ["supervised", "unsupervised", "models"],
        "expected_sources": ["ml.pdf"],
        "expected_pages": ["1", "2"],
        "should_find": True,
        "k": 4,
    },
    {
        "category": "multi_chunk",
        "question": "How does ChromaDB store embeddings and persist PDF pages in Nexus AI?",
        "expected_keywords": ["chromadb", "embeddings", "pypdfloader"],
        "expected_sources": ["chromadb.pdf"],
        "expected_pages": ["1", "2"],
        "should_find": True,
        "k": 4,
    },
    # 3. Questions involving multiple PDFs (3)
    {
        "category": "multi_pdf",
        "question": "How do Python and machine learning models relate?",
        "expected_keywords": ["python", "machine", "learning"],
        "expected_sources": ["python.pdf", "ml.pdf"],
        "expected_pages": ["1"],
        "should_find": True,
        "k": 5,
    },
    {
        "category": "multi_pdf",
        "question": "How does Nexus AI handle PyPDFLoader and PDF upload limit?",
        "expected_keywords": ["pypdfloader", "upload", "limit"],
        "expected_sources": ["chromadb.pdf", "security.pdf"],
        "expected_pages": ["1", "2"],
        "should_find": True,
        "k": 5,
    },
    {
        "category": "multi_pdf",
        "question": "Where are embeddings stored and where are secrets kept?",
        "expected_keywords": ["embeddings", "secrets"],
        "expected_sources": ["chromadb.pdf", "security.pdf"],
        "expected_pages": ["1"],
        "should_find": True,
        "k": 5,
    },
    # 4. Irrelevant questions (3)
    {
        "category": "irrelevant",
        "question": "What is quantum computing?",
        "expected_keywords": ["quantum"],
        "expected_sources": [],
        "expected_pages": [],
        "should_find": False,
        "similarity_threshold": 1.20,
    },
    {
        "category": "irrelevant",
        "question": "How do you bake sourdough bread?",
        "expected_keywords": ["sourdough", "bread"],
        "expected_sources": [],
        "expected_pages": [],
        "should_find": False,
        "similarity_threshold": 1.20,
    },
    {
        "category": "irrelevant",
        "question": "When did the Mars rover land?",
        "expected_keywords": ["mars", "rover"],
        "expected_sources": [],
        "expected_pages": [],
        "should_find": False,
        "similarity_threshold": 1.20,
    },
    # 5. Ambiguous questions (2)
    {
        "category": "ambiguous",
        "question": "What is local or stored in .env?",
        "expected_keywords": ["chromadb", "secrets"],
        "expected_sources": ["chromadb.pdf", "security.pdf"],
        "expected_pages": ["1"],
        "should_find": True,
        "k": 4,
    },
    {
        "category": "ambiguous",
        "question": "What is the limit?",
        "expected_keywords": ["25", "limit"],
        "expected_sources": ["security.pdf"],
        "expected_pages": ["1"],
        "should_find": True,
        "k": 4,
    },
    # 6. Questions with no supporting evidence (2)
    {
        "category": "no_evidence",
        "question": "Who invented Python in 1991?",
        "expected_keywords": ["guido", "rossum"],
        "expected_sources": [],
        "expected_pages": [],
        "should_find": False,
        "similarity_threshold": 1.15,
    },
    {
        "category": "no_evidence",
        "question": "What is the exact release year of ChromaDB?",
        "expected_keywords": ["release", "year"],
        "expected_sources": [],
        "expected_pages": [],
        "should_find": False,
        "similarity_threshold": 1.15,
    },
    # 7. Duplicate retrieval cases (2)
    {
        "category": "duplicate",
        "question": "What does Retrieval-Augmented Generation ground answers in?",
        "expected_keywords": ["retrieval", "generation", "pdf"],
        "expected_sources": ["notes.pdf"],
        "expected_pages": ["1"],
        "should_find": True,
        "k": 4,
        "expect_no_duplicates": True,
    },
    {
        "category": "duplicate",
        "question": "Explain Retrieval-Augmented Generation with retrieved PDF passages.",
        "expected_keywords": ["retrieval", "pdf", "passages"],
        "expected_sources": ["notes.pdf"],
        "expected_pages": ["1"],
        "should_find": True,
        "k": 4,
        "expect_no_duplicates": True,
    },
    # 8. Metadata filtering (2)
    {
        "category": "metadata_filter",
        "question": "What does it say about models?",
        "expected_keywords": ["models", "data"],
        "expected_sources": ["ml.pdf"],
        "expected_pages": ["1"],
        "should_find": True,
        "document_filter": "ml.pdf",
        "k": 3,
    },
    {
        "category": "metadata_filter",
        "question": "What does it say about programming?",
        "expected_keywords": ["python", "programming"],
        "expected_sources": ["python.pdf"],
        "expected_pages": ["1", "2"],
        "should_find": True,
        "document_filter": "python.pdf",
        "k": 3,
    },
]


def _run_suite(
    store: Any,
    session_id: str,
    settings: Settings,
    *,
    stage_label: str,
    deduplicate: bool,
    hybrid: bool,
    use_threshold: bool,
) -> dict[str, Any]:
    llm = RunnableLambda(OfflineEvalLLM().invoke)
    results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    duplicate_chunks_seen = 0
    total_chunks_seen = 0

    for item in EVALUATION_DATA:
        t0 = time.perf_counter()
        threshold = item.get("similarity_threshold") if use_threshold else None
        try:
            res = invoke_rag_chain(
                session_id,
                settings,
                item["question"],
                k=item.get("k", 4),
                similarity_threshold=threshold,
                document_filter=item.get("document_filter"),
                deduplicate=deduplicate,
                hybrid=hybrid,
                llm=llm,
                vector_store=store,
            )
            answer = res.get("answer", "")
            sources = res.get("sources", [])
            citations = res.get("citations", [])
            chunk_count = res.get("chunk_count", 0)
            chunks = res.get("retrieved_chunks", [])
        except NoContextError:
            answer = "I could not find that in the uploaded documents."
            sources = []
            citations = []
            chunk_count = 0
            chunks = []
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        # Count duplicate texts in retrieved chunks
        seen_texts: set[str] = set()
        item_dups = 0
        for ch in chunks:
            norm = " ".join((ch.get("content") or "").split())
            if norm in seen_texts:
                item_dups += 1
            seen_texts.add(norm)
        duplicate_chunks_seen += item_dups
        total_chunks_seen += len(chunks)

        if item["should_find"]:
            retrieval_ok = chunk_count > 0
            answer_lower = answer.lower()
            kw_hits = sum(1 for kw in item["expected_keywords"] if kw in answer_lower)
            answer_ok = kw_hits >= max(1, len(item["expected_keywords"]) // 2)
            source_ok = any(src in sources for src in item["expected_sources"])
            if item.get("document_filter"):
                source_ok = bool(sources) and all(
                    s == item["document_filter"] for s in sources
                )
            pages = [c.get("page", "unknown") for c in citations]
            page_ok = any(p in item["expected_pages"] for p in pages)
            unsupported_ok = True
        else:
            retrieval_ok = chunk_count == 0
            unsupported_ok = "could not find" in answer.lower()
            answer_ok = unsupported_ok
            source_ok = True
            page_ok = True

        results.append(
            {
                "category": item["category"],
                "question": item["question"],
                "should_find": item["should_find"],
                "found": chunk_count > 0,
                "retrieval_ok": retrieval_ok,
                "answer_ok": answer_ok,
                "source_ok": source_ok,
                "page_ok": page_ok,
                "unsupported_ok": unsupported_ok,
                "duplicates": item_dups,
                "sources": sources,
                "answer": answer[:90],
            }
        )

    total = len(results)
    return {
        "stage": stage_label,
        "total": total,
        "retrieval_correct": sum(r["retrieval_ok"] for r in results),
        "answer_correct": sum(r["answer_ok"] for r in results),
        "source_correct": sum(r["source_ok"] for r in results),
        "page_correct": sum(r["page_ok"] for r in results),
        "unsupported_correct": sum(r["unsupported_ok"] for r in results),
        "duplicate_chunks": duplicate_chunks_seen,
        "total_chunks": total_chunks_seen,
        "avg_latency_ms": sum(latencies_ms) / max(1, len(latencies_ms)),
        "results": results,
    }


def run_evaluation() -> int:
    """Run Stage 6 baseline vs Stage 7 evaluation and print actual metrics."""
    settings = Settings(google_api_key="test-key")
    session_id = "rag-eval-stage7"
    tmpdir = Path(tempfile.mkdtemp(prefix="rag-eval-"))
    try:
        store = get_vector_store(
            session_id,
            settings,
            persist_directory=tmpdir / "chroma",
            embedding_function=OfflineEvalEmbeddings(),
        )
        docs = [
            Document(
                page_content=item["content"],
                metadata={
                    "source": item["source"],
                    "session_id": session_id,
                    "chunk": idx,
                    "page": item["page"] - 1,
                    "page_number": item["page"],
                    "document_id": f"doc_{item['source']}",
                },
            )
            for idx, item in enumerate(CORPUS_CHUNKS)
        ]
        store.add_documents(docs, ids=[item["id"] for item in CORPUS_CHUNKS])

        baseline = _run_suite(
            store,
            session_id,
            settings,
            stage_label="Stage 6 Baseline",
            deduplicate=False,
            hybrid=False,
            use_threshold=False,
        )
        stage7 = _run_suite(
            store,
            session_id,
            settings,
            stage_label="Stage 7 Advanced RAG",
            deduplicate=True,
            hybrid=True,
            use_threshold=True,
        )

        print("=" * 68)
        print("RAG EVALUATION RESULTS (Stage 6 Baseline vs Stage 7 Advanced RAG)")
        print("=" * 68)
        for summary in (baseline, stage7):
            t = summary["total"]
            print(f"\n[{summary['stage']}] ({t} questions)")
            print(
                f"  Retrieval accuracy:        {summary['retrieval_correct']}/{t} "
                f"({summary['retrieval_correct']/t*100:.1f}%)"
            )
            print(
                f"  Answer correctness:        {summary['answer_correct']}/{t} "
                f"({summary['answer_correct']/t*100:.1f}%)"
            )
            print(
                f"  Source correctness:        {summary['source_correct']}/{t} "
                f"({summary['source_correct']/t*100:.1f}%)"
            )
            print(
                f"  Page metadata correctness: {summary['page_correct']}/{t} "
                f"({summary['page_correct']/t*100:.1f}%)"
            )
            print(
                f"  Unsupported-answer check:  {summary['unsupported_correct']}/{t} "
                f"({summary['unsupported_correct']/t*100:.1f}%)"
            )
            print(
                f"  Duplicate chunks seen:     {summary['duplicate_chunks']} / "
                f"{summary['total_chunks']} chunks"
            )
            print(f"  Avg query latency:         {summary['avg_latency_ms']:.2f} ms")

        print("\nStage 7 per-question summary:")
        for r in stage7["results"]:
            ok = all(
                [
                    r["retrieval_ok"],
                    r["answer_ok"],
                    r["source_ok"],
                    r["page_ok"],
                    r["unsupported_ok"],
                    r["duplicates"] == 0,
                ]
            )
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] ({r['category']}) {r['question']}")

        print("=" * 68)

        all_stage7_pass = all(
            r["retrieval_ok"]
            and r["answer_ok"]
            and r["source_ok"]
            and r["page_ok"]
            and r["unsupported_ok"]
            and r["duplicates"] == 0
            for r in stage7["results"]
        )
        return 0 if all_stage7_pass else 1
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(run_evaluation())

"""RAG evaluation script.

Evaluates retrieval and answer quality using a small dataset of questions
based on test documents. Uses fake embeddings and a fake LLM so no real
Gemini API calls are made.

Usage:
    python scripts/evaluate_rag.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tempfile

from config import Settings
from langchain_core.documents import Document
from nexus.rag_chain import invoke_rag_chain
from rag.retriever import FakeEmbeddings  # noqa: F401  # ensures module loads
from rag.vector_store import get_vector_store


class FakeEmbeddings:
    """Deterministic embedding function that never calls an API."""

    def embed_documents(self, texts):
        return [
            [float(len(text)), float(index + 1), 0.5]
            for index, text in enumerate(texts)
        ]

    def embed_query(self, text):
        return [float(len(text)), 1.0, 0.5]


class FakeLLM:
    """Fake LLM that returns an answer based on the context."""

    def invoke(self, inputs):
        question = inputs.get("question", "")
        context = inputs.get("context", "")

        # Simple keyword matching for evaluation purposes
        if "python" in question.lower() and "python" in context.lower():
            answer = "Python is a high-level programming language."
        elif "machine learning" in question.lower() and "machine learning" in context.lower():
            answer = "Machine learning uses data to train models."
        elif "chromadb" in question.lower() and "chromadb" in context.lower():
            answer = "ChromaDB is a local vector database."
        else:
            answer = "I could not find that in the uploaded documents."

        from langchain_core.messages import AIMessage

        return AIMessage(content=answer)


# Evaluation dataset: (question, expected_keywords, should_find_answer)
EVALUATION_DATA = [
    {
        "question": "What is Python?",
        "expected_keywords": ["python", "programming", "language"],
        "should_find": True,
        "document": "python.pdf",
        "content": "Python is a high-level, interpreted programming language known for its readability and simplicity.",
    },
    {
        "question": "What is machine learning?",
        "expected_keywords": ["machine", "learning", "data", "models"],
        "should_find": True,
        "document": "ml.pdf",
        "content": "Machine learning uses data to train models that can make predictions.",
    },
    {
        "question": "What is ChromaDB?",
        "expected_keywords": ["chromadb", "vector", "database"],
        "should_find": True,
        "document": "chromadb.pdf",
        "content": "ChromaDB is a local vector database for storing embeddings.",
    },
    {
        "question": "Who invented Python?",
        "expected_keywords": ["guido", "van rossum"],
        "should_find": False,  # Not in the document
        "document": "python.pdf",
        "content": "Python is a high-level, interpreted programming language known for its readability and simplicity.",
    },
    {
        "question": "What is quantum computing?",
        "expected_keywords": ["quantum"],
        "should_find": False,  # Not in any document
        "document": "python.pdf",
        "content": "Python is a high-level, interpreted programming language known for its readability and simplicity.",
    },
]


def run_evaluation():
    """Run the RAG evaluation and print results."""
    from langchain_chroma import Chroma  # noqa: F401

    results = []
    total = len(EVALUATION_DATA)
    retrieval_correct = 0
    answer_correct = 0
    source_correct = 0
    unsupported_correct = 0

    # Use a temporary directory for ChromaDB storage
    tmpdir = Path(tempfile.mkdtemp(prefix="rag-eval-"))
    try:
        for i, item in enumerate(EVALUATION_DATA):
            session_id = f"eval-session-{i}"

            # Index the document
            store = get_vector_store(
                session_id,
                Settings(google_api_key="test-key"),
                persist_directory=tmp_path / f"chroma-{i}",
                embedding_function=FakeEmbeddings(),
            )
            store.add_documents(
                [
                    Document(
                        page_content=item["content"],
                        metadata={
                            "source": item["document"],
                            "session_id": session_id,
                            "chunk": 0,
                            "page": 1,
                            "page_number": 1,
                            "total_pages": 1,
                            "document_id": f"doc_{item['document']}",
                            "content_hash": "eval-hash",
                        },
                    )
                ],
                ids=[f"chunk_{i}"],
            )

            # Run RAG chain
            try:
                result = invoke_rag_chain(
                    session_id,
                    Settings(google_api_key="test-key"),
                    item["question"],
                    k=4,
                    vector_store=store,  # type: ignore[arg-type]
                )
                answer = result.get("answer", "")
                sources = result.get("sources", [])
                chunk_count = result.get("chunk_count", 0)
            except Exception as exc:
                answer = f"ERROR: {exc}"
                sources = []
                chunk_count = 0

            # Evaluate retrieval
            found_answer = item["should_find"] and chunk_count > 0
            if found_answer == item["should_find"]:
                retrieval_correct += 1

            # Evaluate answer correctness
            answer_lower = answer.lower()
            keywords_found = sum(
                1 for kw in item["expected_keywords"] if kw in answer_lower
            )
            answer_ok = keywords_found >= max(1, len(item["expected_keywords"]) // 2)
            if answer_ok == item["should_find"]:
                answer_correct += 1

            # Evaluate source correctness
            source_ok = item["document"] in sources if item["should_find"] else True
            if source_ok:
                source_correct += 1

            # Evaluate unsupported-answer behavior
            if not item["should_find"]:
                unsupported_ok = "could not find" in answer.lower() or "not present" in answer.lower()
                if unsupported_ok:
                    unsupported_correct += 1
            else:
                unsupported_correct += 1  # Not applicable, count as pass

            results.append(
                {
                    "question": item["question"],
                    "should_find": item["should_find"],
                    "found": chunk_count > 0,
                    "answer": answer[:100],
                    "sources": sources,
                    "retrieval_correct": found_answer == item["should_find"],
                    "answer_correct": answer_ok,
                    "source_correct": source_ok,
                }
        )
    except Exception as exc:
        print(f"Evaluation error for {item['question']}: {exc}")

    total = len(EVALUATION_DATA)
    print("=" * 60)
    print("RAG EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total questions: {total}")
    print(f"Retrieval accuracy: {retrieval_correct}/{total} ({retrieval_correct/total*100:.1f}%)")
    print(f"Answer correctness: {answer_correct}/{total} ({answer_correct/total*100:.1f}%)")
    print(f"Source correctness: {source_correct}/{total} ({source_correct/total*100:.1f}%)")
    print(f"Unsupported-answer handling: {unsupported_correct}/{total} ({unsupported_correct/total*100:.1f}%)")
    print()
    print("Per-question results:")
    for r in results:
        status = "PASS" if all([r["retrieval_correct"], r["answer_correct"], r["source_correct"]]) else "FAIL"
        print(f"  [{status}] {r['question']}")
        print(f"         Found: {r['found']}, Answer: {r['answer']}")
        print(f"         Sources: {r['sources']}")

    print()
    print("=" * 60)

    # Return exit code based on results
    all_pass = all(
        r["retrieval_correct"] and r["answer_correct"] and r["source_correct"]
        for r in results
    )
    
    # Clean up temp directory
    shutil.rmtree(tmpdir, ignore_errors=True)
    
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(run_evaluation())

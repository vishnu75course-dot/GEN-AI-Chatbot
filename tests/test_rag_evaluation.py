from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_evaluate_rag_script_runs(tmp_path):
    """The evaluate_rag.py script should run without errors."""
    import subprocess

    result = subprocess.run(
        [sys.executable, "scripts/evaluate_rag.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )

    # The script should complete (exit code 0 means all evaluations passed)
    assert result.returncode == 0, f"Script failed: {result.stderr}"
    assert "RAG EVALUATION RESULTS" in result.stdout
    assert "Retrieval accuracy" in result.stdout
    print(result.stdout)  # Show output for debugging


def test_retrieval_with_mock_llm_returns_context():
    """RAG retrieval should return relevant chunks from ChromaDB."""
    from config import Settings
    from langchain_core.messages import AIMessage
    from nexus.rag_chain import invoke_rag_chain
    from rag.retriever import FakeEmbeddings
    from rag.vector_store import get_vector_store

    from langchain_chroma import Chroma  # noqa: F401

    tmpdir = Path(tempfile.mkdtemp(prefix="rag-eval-"))
    try:
        store = get_vector_store(
            "eval-session",
            Settings(google_api_key="test-key"),
            persist_directory=tmpdir / "chroma",
            embedding_function=FakeEmbeddings(),
        )
        store.add_documents(
            [
                Document(
                    page_content="The capital of France is Paris.",
                    metadata={
                        "source": "france.pdf",
                        "session_id": "eval-session",
                        "chunk": 0,
                        "page": 1,
                        "page_number": 1,
                        "total_pages": 1,
                        "document_id": "doc_france.pdf",
                        "content_hash": "hash-france",
                    },
                )
            ],
            ids=["chunk_france"],
        )

        class FakeLLM:
            def invoke(self, inputs):
                # Handle ChatPromptValue (LangChain's message format)
                if hasattr(inputs, 'messages'):
                    # Extract question from the last user/message content
                    question = ""
                    for msg in reversed(inputs.messages):
                        if hasattr(msg, 'content') and msg.content:
                            question = str(msg.content)
                            break
                    context = inputs.get("context", "") if hasattr(inputs, 'get') else ""
                elif hasattr(inputs, 'to_dict'):
                    dict_inputs = inputs.to_dict()
                    question = dict_inputs.get("question", "")
                    context = dict_inputs.get("context", "")
                else:
                    question = inputs.get("question", "")
                    context = inputs.get("context", "")
                if "paris" in context.lower() or "capital" in question.lower():
                    answer = "The capital of France is Paris."
                else:
                    answer = "I could not find that in the uploaded documents."
                return AIMessage(content=answer)

        result = invoke_rag_chain(
            "eval-session",
            Settings(google_api_key="test-key"),
            "What is the capital of France?",
            k=4,
            llm=RunnableLambda(FakeLLM().invoke),
            vector_store=store,  # type: ignore[arg-type]
        )

        assert result["chunk_count"] >= 1
        assert "france.pdf" in result["sources"]
        assert "Paris" in result["answer"] or "could not find" not in result["answer"].lower()
    except Exception:
        raise
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_rag_handles_irrelevant_question():
    """Questions unrelated to documents should return no-context message."""
    import tempfile

    from config import Settings
    from langchain_core.messages import AIMessage
    from nexus.rag_chain import invoke_rag_chain, NoContextError
    from rag.retriever import FakeEmbeddings
    from rag.vector_store import get_vector_store

    class FakeLLM:
        def invoke(self, inputs):
            # Handle ChatPromptValue (LangChain's message format)
            if hasattr(inputs, 'messages'):
                # Extract question from the last user/message content
                question = ""
                for msg in reversed(inputs.messages):
                    if hasattr(msg, 'content') and msg.content:
                        question = str(msg.content)
                        break
                return AIMessage(content="I could not find that in the uploaded documents.")
            elif hasattr(inputs, 'to_dict'):
                dict_inputs = inputs.to_dict()
                return AIMessage(content="I could not find that in the uploaded documents.")
            else:
                return AIMessage(content="I could not find that in the uploaded documents.")

    tmpdir = Path(tempfile.mkdtemp(prefix="rag-eval-"))
    try:
        store = get_vector_store(
            "eval-session-2",
            Settings(google_api_key="test-key"),
            persist_directory=tmpdir / "chroma",
            embedding_function=FakeEmbeddings(),
        )
        # Empty store - no documents

        try:
            result = invoke_rag_chain(
                "eval-session-2",
                Settings(google_api_key="test-key"),
                "What is the meaning of life?",
                k=4,
                llm=FakeLLM(),
                vector_store=store,  # type: ignore[arg-type]
            )
        except NoContextError as exc:
            result = {"answer": str(exc)}

        assert "could not find" in result["answer"].lower()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_rag_document_filtering():
    """Filtering by document should only return chunks from that document."""
    import tempfile

    from config import Settings
    from langchain_core.messages import AIMessage
    from nexus.rag_chain import invoke_rag_chain
    from rag.retriever import FakeEmbeddings
    from rag.vector_store import get_vector_store

    class FakeLLM:
        def invoke(self, inputs):
            # Handle ChatPromptValue (LangChain's message format)
            if hasattr(inputs, 'messages'):
                # Extract question from the last user/message content
                question = ""
                for msg in reversed(inputs.messages):
                    if hasattr(msg, 'content') and msg.content:
                        question = str(msg.content)
                        break
                context = inputs.get("context", "") if hasattr(inputs, 'get') else ""
            elif hasattr(inputs, 'to_dict'):
                dict_inputs = inputs.to_dict()
                question = dict_inputs.get("question", "")
                context = dict_inputs.get("context", "")
            else:
                question = inputs.get("question", "")
                context = inputs.get("context", "")
                if "programming" in question.lower() and "python" in context.lower():
                    answer = "Python is a programming language."
                else:
                    answer = "I could not find that in the uploaded documents."
                return AIMessage(content=answer)

    tmpdir = Path(tempfile.mkdtemp(prefix="rag-eval-"))
    try:
        store = get_vector_store(
            "eval-session-3",
            Settings(google_api_key="test-key"),
            persist_directory=tmpdir / "chroma",
            embedding_function=FakeEmbeddings(),
        )
        store.add_documents(
            [
                Document(
                    page_content="Python is great.",
                    metadata={
                        "source": "python.pdf",
                        "session_id": "eval-session-3",
                        "chunk": 0,
                        "page": 1,
                        "page_number": 1,
                        "total_pages": 1,
                        "document_id": "doc_python.pdf",
                        "content_hash": "hash-py",
                    },
                ),
                Document(
                    page_content="Java is also great.",
                    metadata={
                        "source": "java.pdf",
                        "session_id": "eval-session-3",
                        "chunk": 0,
                        "page": 1,
                        "page_number": 1,
                        "total_pages": 1,
                        "document_id": "doc_java.pdf",
                        "content_hash": "hash-java",
                    },
                ),
            ],
            ids=["chunk_python", "chunk_java"],
        )

        # Filter to python.pdf only
        result = invoke_rag_chain(
            "eval-session-3",
            Settings(google_api_key="test-key"),
            "programming",
            k=4,
            document_filter="python.pdf",
            llm=RunnableLambda(FakeLLM().invoke),
            vector_store=store,  # type: ignore[arg-type]
        )

        assert result["chunk_count"] >= 1
        assert all("python.pdf" in s for s in result["sources"])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
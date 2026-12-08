# Nexus AI - Intelligent AI Chatbot

Nexus AI is a professional, modular AI chatbot built with **Streamlit**, **LangChain
(LCEL)**, **Google Gemini**, **ChromaDB** and **SQLite**. It supports multi-session
chat, streaming answers, PDF question-answering (RAG), document summarization,
model switching, usage tracking and error history.

The project is designed as a final-year AI & Data Science submission and a GitHub
portfolio piece, and is written to be read: every module teaches a LangChain or
LLM-engineering concept.

---

## Table of contents

1. [Highlights](#highlights)
2. [Architecture](#architecture)
3. [Request lifecycle](#request-lifecycle)
4. [Tech stack](#tech-stack)
5. [Project structure](#project-structure)
6. [LangChain concepts explained](#langchain-concepts-explained)
7. [Embeddings and ChromaDB](#embeddings-and-chromadb-stage-5)
8. [Setup](#setup)
9. [Configuration](#configuration)
10. [Running Nexus AI](#running-nexus-ai)
11. [Using the app](#using-the-app)
12. [Testing](#testing)
13. [Security and privacy](#security-and-privacy)
14. [Design decisions](#design-decisions)
15. [Troubleshooting](#troubleshooting)
16. [Roadmap](#roadmap)
17. [Learning outcomes](#learning-outcomes)

---

## Highlights

- Multi-session chat with rename, delete and clear.
- Contextual responses using persisted conversation history.
- Five configurable assistant personalities (general, Python tutor, AI/ML tutor,
  career advisor and technical interviewer).
- Beginner/intermediate/advanced difficulty and Simple English/Tanglish output.
- Dynamic `ChatPromptTemplate` variables plus `StrOutputParser` and a validated
  `StructuredAnswer` schema.
- Offline prompt-evaluation helpers with an optional live Gemini script.
- Token streaming into the Streamlit chat UI.
- Switch between Gemini models per conversation.
- Upload PDFs, split and embed them, then ask grounded questions (RAG).
- Dedicated PDF processing layer with validation, metadata, previews and
  per-document removal.
- Persistent ChromaDB vector database with chunk counts, indexed document names,
  duplicate prevention and selected-document deletion.
- Summarize uploaded documents with typed structured output.
- Copy any AI response with a one-click clipboard button.
- Per-session and all-time token usage from Gemini usage metadata.
- Error log with timestamps for debugging.
- Local-first: SQLite + ChromaDB on disk, secrets in `.env`.
- Modular layout: core logic (`nexus/`) is independent of the UI (`ui/`).

---

## Architecture

```text
+--------------------------------------------------------------+
|                        Streamlit UI                          |
|  app.py  ->  ui/sidebar.py   ui/chat.py   ui/components.py   |
|  (sessions, model, uploads)   (transcript, RAG, streaming)   |
+------------------------------+-------------------------------+
                               |
                               v
+--------------------------------------------------------------+
|                  Application core (nexus/)                   |
|                                                              |
|  llm.py       Gemini chat model factory                      |
|  prompts.py   personalities + dynamic ChatPromptTemplate     |
|  chains.py    LCEL chains, streaming, parsers, structured out|
|  evaluation.py prompt evaluation and personality comparison  |
|  rag.py       RAG orchestration (embed/store/retrieve)       |
|  database.py  SQLite repository (sessions/messages/usage)    |
|  utils.py     small helpers                                  |
+------------------+---------------------------+---------------+
                   |                           |
                   v                           v
+--------------------------------------------------------------+
|        rag/ - PDF processing and vector storage services      |
|  document_loader.py  validate -> temp file -> PyPDFLoader    |
|  text_splitter.py    validated RecursiveCharacterTextSplitter|
|  embeddings.py       configurable Gemini embedding factory   |
|  vector_store.py     persistent ChromaDB upsert/stats/delete |
+--------------------------------------------------------------+
                   |                           |
                   v                           v
          +------------------+        +--------------------+
          |  Google Gemini   |        |  ChromaDB (local)  |
          |  chat + embed    |        |  per-session index |
          +------------------+        +--------------------+
                   |                           |
                   v                           v
          +------------------------------------------+
          |  SQLite (data/nexus.db)                  |
          |  sessions, messages, documents, usage,   |
          |  errors                                  |
          +------------------------------------------+
```

### Why this layering

- **UI vs core.** The `nexus/` package knows nothing about Streamlit. You could
  expose the same core through FastAPI, Chainlit or a CLI without rewrites.
- **Repository pattern.** `ChatDatabase` is the only place that runs SQL. The UI
  calls methods such as `add_message`, `list_sessions`, `log_usage`.
- **One model factory.** `nexus/llm.py` is the seam for swapping Gemini for
  OpenAI, Anthropic or a local Ollama model.

---

## Request lifecycle

A normal chat message flows through the system like this:

1. User types in `st.chat_input` (`ui/chat.py:handle_chat_input`).
2. Prior messages are loaded from SQLite and converted into
   `HumanMessage`/`AIMessage` objects (conversation memory).
3. The user message is persisted and, on the first turn, the session is renamed.
4. If document mode is on, the question is embedded and the top-k chunks are
   retrieved from that session's Chroma collection.
5. An LCEL chain `prompt | llm` is built with the selected personality,
   difficulty, language, history (and retrieved context) injected into the
   prompt.
6. The chain is streamed; tokens are written to the chat UI live.
7. The final assistant message is persisted, Gemini `usage_metadata` is logged,
   and a copy button is rendered.

---

## Tech stack

| Layer            | Technology                                              |
|------------------|---------------------------------------------------------|
| UI               | Streamlit, custom CSS, `st.chat_message`/`st.chat_input` |
| Orchestration    | LangChain, LangChain Core, LCEL                         |
| LLM              | Google Gemini via `langchain-google-genai`              |
| Embeddings       | Google Generative AI embeddings                         |
| Vector store     | ChromaDB via `langchain-chroma`                         |
| PDF loading      | `PyPDFLoader` (`langchain-community` + `pypdf`)         |
| Splitting        | `RecursiveCharacterTextSplitter`                        |
| Persistence      | SQLite (standard library `sqlite3`)                     |
| Config           | `python-dotenv` + a dataclass `Settings`                |
| Testing          | pytest                                                  |

---

## Project structure

```text
AI chatbot langchain/
|-- app.py                  # Streamlit entry point and page wiring
|-- config.py               # Settings, paths, model registry
|-- requirements.txt
|-- requirements-dev.txt
|-- .env.example            # Copy to .env and add your key
|-- .gitignore
|-- .streamlit/
|   `-- config.toml         # Theme + upload limit
|-- nexus/                  # Application core (UI-independent)
|   |-- llm.py              # Gemini chat model factory
|   |-- prompts.py          # Personalities + dynamic ChatPromptTemplate
|   |-- chains.py           # LCEL chains, parsers, structured output
|   |-- evaluation.py       # Prompt evaluation and personality comparison
|   |-- rag.py              # RAG orchestration: embed, store, retrieve
|   |-- database.py         # SQLite repository
|   `-- utils.py            # Helpers
|-- rag/                    # UI-independent PDF + vector services
|   |-- document_loader.py  # Validation, safe temp files, PyPDFLoader
|   |-- text_splitter.py    # Validated RecursiveCharacterTextSplitter
|   |-- embeddings.py       # Configurable Gemini embedding factory
|   `-- vector_store.py     # Persistent ChromaDB storage and statistics
|-- ui/                     # Streamlit presentation layer
|   |-- styles.py           # Custom CSS
|   |-- components.py       # Header, empty state, copy button, chips
|   |-- sidebar.py          # Sessions, model, documents, vector DB, usage
|   `-- chat.py             # Transcript, RAG chat, summarization
|-- scripts/
|   |-- evaluate_prompts.py # Optional live Gemini prompt evaluation
|   `-- smoke_test.py       # No-API import/wiring check
|-- tests/
|   |-- test_app_smoke.py    # Headless Streamlit boot (no API calls)
|   |-- test_chains.py       # LCEL streaming, parser and prompt wiring
|   |-- test_config.py       # Settings, paths and model registry
|   |-- test_database.py     # SQLite CRUD, migrations and cascades
|   |-- test_document_loader.py # PDF validation/extraction/error handling
|   |-- test_documents_ui.py # Document + vector panel UI and removal
|   |-- test_embeddings.py   # Embedding configuration with fake clients
|   |-- test_evaluation.py   # Offline prompt-evaluation behaviour
|   |-- test_memory.py       # Memory, session isolation and UI settings
|   |-- test_parsers.py      # Structured-answer validation and errors
|   |-- test_personalities.py# Personalities and dynamic prompt variables
|   |-- test_prompts.py      # Chat vs RAG prompt construction
|   |-- test_rag.py          # RAG helpers + PDF ingestion with fake vectors
|   |-- test_summary.py      # Structured summary parsing and model failures
|   |-- test_summary_ui.py   # Multi-document summary flow and UI errors
|   |-- test_text_splitter.py # Chunk settings, overlap and metadata
|   |-- test_vector_store.py # ChromaDB storage, metadata and deletion
|   `-- test_utils.py        # Title, bytes, text and summary helpers
`-- data/                   # Created at runtime, git-ignored
    |-- nexus.db
    |-- uploads/
    `-- chroma/
```

---

## LangChain concepts explained

This section is the "why" behind the code. Read it alongside the referenced files.

### 1. Messages and prompts

LLMs are stateless: each call only sees what you send. LangChain models that in
typed message objects:

- `SystemMessage` - behavior/role instructions.
- `HumanMessage` - the user turn.
- `AIMessage` - the assistant turn.

`ChatPromptTemplate.from_messages` builds a reusable template. The special
`MessagesPlaceholder("history")` is where the persisted conversation is injected
at call time (`nexus/prompts.py`). This is the foundation of chatbot memory.

### 2. LCEL (LangChain Expression Language)

LCEL composes *Runnables* with the pipe operator:

```python
chain = prompt | llm            # nexus/chains.py
```

The result supports `.invoke()`, `.stream()`, `.batch()` and async variants.
This project uses `prompt | llm` (rather than adding `StrOutputParser`) so we can
read Gemini's `usage_metadata` from the raw message while still streaming text.

### 3. Streaming

`chain.stream(inputs)` yields `AIMessageChunk` objects. `stream_chain` in
`nexus/chains.py` accumulates them (for usage metadata) while yielding plain
text for `st.write_stream`, which renders tokens progressively in the UI.

### 4. Conversation memory

Memory here is explicit and durable, not in-process:

- Every message is written to SQLite.
- On each request, prior rows are converted to LangChain messages and passed via
  the `history` placeholder.

This survives restarts and supports multiple independent sessions. (LangChain
also offers `RunnableWithMessageHistory`; explicit persistence was chosen because
it integrates cleanly with a custom SQLite store and per-session RAG.)

### 5. RAG (Retrieval-Augmented Generation)

RAG grounds answers in your documents (`nexus/rag.py` + `rag/`):

1. **Validate and load** - `rag/document_loader.py` checks the extension, size
   and `%PDF-` header, writes a safely named temporary file and uses
   `PyPDFLoader` to return one `Document` per page.
2. **Split** - `rag/text_splitter.py` uses a validated
   `RecursiveCharacterTextSplitter` to split pages into overlapping chunks
   (`CHUNK_SIZE`, `CHUNK_OVERLAP`). Overlap preserves context across boundaries.
3. **Embed** - Gemini embeddings turn each chunk into a vector.
4. **Store** - vectors go into a Chroma collection scoped to the session.
5. **Retrieve** - the question is embedded and the top-k most similar chunks are
   returned by the retriever.
6. **Generate** - retrieved chunks are inserted into the prompt as `context`, and
   the RAG system prompt instructs the model to answer only from that context.

Per-session collections mean deleting a chat can delete its vectors cleanly and
documents never leak between conversations. Stage 5 also prevents duplicate
filenames and can delete all vectors belonging to one selected document.

### 6. Structured output

`nexus/chains.py` defines a Pydantic model `DocumentSummary`. Using
`llm.with_structured_output(DocumentSummary, include_raw=True)` makes Gemini
return validated, typed JSON instead of free text. `include_raw=True` keeps the
underlying `AIMessage` so usage tokens can still be recorded. This is how the
"Summarize document" feature returns a title, summary, key points and suggested
questions reliably.

### 7. Advanced prompt engineering (Stage 3)

`nexus/prompts.py` defines five `Personality` objects. Each has a role,
instructions, response style and behaviour. The dynamic template receives five
kinds of input:

```python
prompt = chat_prompt(with_defaults=False)
inputs = build_prompt_inputs(
    personality="python_tutor",
    difficulty="beginner",
    response_language="tanglish",
    question="Explain Python functions.",
    history=previous_messages,
)
chain = prompt | llm | StrOutputParser()
answer = chain.invoke(inputs)
```

The UI stores personality, difficulty and language per session, so changing a
setting never deletes messages. The selected values are bound into the prompt
with `.partial()` before the chain runs.

`nexus/chains.py` also demonstrates two output approaches:

- `StrOutputParser` for plain-string results (used by prompt evaluation).
- `StructuredAnswer` with `with_structured_output(..., include_raw=True)` for
  validated JSON containing `answer`, `topic`, `difficulty`, `examples` and
  `key_points`. `parse_structured_answer()` accepts the raw LangChain payload,
  JSON strings or dictionaries, and raises a clear `StructuredOutputError` for
  malformed responses.

`nexus/evaluation.py` runs five representative prompts across personalities and
compares structure (success, length, code blocks, examples, structured fields),
not hardcoded model wording.

### 8. Prompts as engineering artifacts

Prompts live in `nexus/prompts.py`, separated from logic. The RAG prompt
explicitly forbids answering from outside knowledge, which reduces hallucination
and makes grounded citations meaningful.

---

## Embeddings and ChromaDB (Stage 5)

### What is an embedding?

An **embedding** is a list of numbers (a vector) that represents the meaning of
text. Texts with similar meaning get vectors that are close together. Embeddings
let a computer compare "car" with "automobile" even though the words differ.

Gemini does not search PDF text directly. It first converts each chunk into an
embedding, and ChromaDB stores those vectors next to the original text.

### What is a vector database?

A normal database searches by exact fields (for example, `filename = 'notes.pdf'`).
A **vector database** stores embeddings and can find vectors that are near each
other. ChromaDB is the vector database used here. It runs locally and persists
its data under `data/chroma/`, so indexed documents survive app restarts.

### How ChromaDB is used in this project

- `rag/embeddings.py` creates the configurable Gemini embedding client.
- `rag/vector_store.py` opens a persistent Chroma collection per chat session.
- Each chunk stores its text plus metadata: `source`, `session_id`, `chunk`,
  `page`, `page_number` and `total_pages`.
- Chunk IDs are deterministic hashes, so Chroma's `upsert` updates an existing
  chunk instead of creating a random duplicate.
- A source filename is checked before indexing. Uploading the same PDF twice is
  rejected with a clear message; delete the indexed document first to re-index it.
- Each session has its own collection (`nexus_<session-id>`), so documents never
  leak between conversations.

### How PDF chunks become vectors

1. `rag/document_loader.py` validates the PDF and extracts one `Document` per page.
2. `rag/text_splitter.py` splits pages into overlapping chunks.
3. `rag/embeddings.py` creates a Gemini embedding model from `.env`.
4. `rag/vector_store.py` sends the chunk text to the embedding model.
5. ChromaDB stores each vector, chunk text and metadata on disk.

```python
from config import get_settings
from rag.vector_store import get_vector_store, index_document_chunks

settings = get_settings()
store = get_vector_store(session_id, settings)
index_document_chunks(session_id, chunks, settings, vector_store=store)
```

The Streamlit sidebar shows the stored chunk count, indexed document names and
per-document chunk/page counts. It also lets you delete one selected indexed
document. This removes its vectors from ChromaDB and its row from SQLite.

### Embedding configuration

| Variable | Purpose |
|---|---|
| `GOOGLE_API_KEY` | Required for Gemini chat and embeddings. |
| `GEMINI_EMBEDDING_MODEL` | Optional embedding model id; defaults to `models/gemini-embedding-001`. |

The API key is read only from `.env` and is never hardcoded or displayed. The
embedding model must be an embedding-capable Gemini model, not a chat model.

### Stage 5 scope

Stage 5 focuses on **embedding generation and vector storage**. The existing
document question-answering path is left unchanged; no new retriever or RAG
question-answering feature is added in this stage.

No new third-party packages were required: the project already depends on
`langchain-google-genai`, `langchain-chroma` and `chromadb`.

---

## Stage 7: Advanced RAG

Stage 7 upgrades the retrieval and context-preparation pipeline while keeping the Stage 5 ChromaDB vector store and Stage 6 RAG chain intact:

- **Metadata-aware retrieval (`rag/retriever.py`):** Supports filtering by one document (`{"source": name}`), multiple documents (`{"source": {"$in": [...]}}`), or a specific `page_number`, while safely handling chunks with incomplete metadata.
- **Advanced chunking (`rag/text_splitter.py`):** Supports configurable `separators`, attaches deterministic `document_id` metadata, preserves `page`/`page_number`, and removes exact duplicate chunks during splitting.
  - *How chunk size & overlap affect retrieval:* Smaller chunks (e.g., 400–600 chars) give pinpoint matching but can lose surrounding context; larger chunks (e.g., 1000–1500 chars) preserve full ideas but may dilute embedding specificity. Overlap (e.g., 150 chars) prevents sentences from being cut in half across chunk boundaries.
  - *Safe re-indexing procedure:* Changing `CHUNK_SIZE` or `CHUNK_OVERLAP` in `.env` only affects newly uploaded PDFs. Existing ChromaDB collections are never auto-deleted. To re-index an existing PDF with new chunk settings, delete that document in the **Vector database** (or **Documents**) sidebar section and upload it again.
- **Distance-based similarity threshold (`rag/retriever.py`):** ChromaDB returns **L2 distance** scores (lower = closer semantic match; `0.0` = exact match). Distance scores are **not** confidence percentages. When no chunk passes the configured threshold, Nexus AI raises `NoContextError` and shows a clear warning instead of guessing.
- **Duplicate context removal & ranking (`rag/retriever.py`, `nexus/rag_chain.py`):** Removes exact/whitespace-normalized duplicate passages (keeping the lowest distance score and richest metadata), ranks chunks by ascending distance, applies `MAX_CONTEXT_CHARS` (`12,000`), and keeps citations aligned with the chunks actually sent to Gemini.
- **Optional hybrid search (`rag/retriever.py`):** An opt-in sidebar toggle (**Hybrid search (semantic + keyword)**) combines ChromaDB semantic ranking with lightweight lexical overlap via Reciprocal Rank Fusion (RRF), improving exact-term/acronym/code lookups without extra dependencies.
- **Retrieval Debug UI (`ui/chat.py`):** Each RAG answer includes a collapsed **Retrieval Debug** expander showing the query, document filter, Top-K, distance threshold, search mode, retrieved chunk count, distance scores, and excerpts (with API keys redacted).
- **20-question RAG evaluation (`scripts/evaluate_rag.py`):** Offline benchmark comparing Stage 6 baseline vs Stage 7 across direct, multi-chunk, multi-PDF, irrelevant, ambiguous, no-evidence, duplicate, and metadata-filtered queries.

---

## Roadmap

- Web-search tool and a LangChain agent.
- Source page citations with clickable PDF references.
- Async streaming and retry/backoff for transient API errors.
- Export conversation as Markdown/PDF.
- Authentication and multi-user profiles.
- Optional local models via Ollama behind the same core interface.

---

## RAG Document Question Answering (Stage 6)

### How RAG works in Nexus AI

When you upload a PDF and enable *Use documents for answers*, Nexus AI:

1. **Embeds your question** using the same Gemini embedding model used for indexing.
2. **Retrieves** the top-K most similar chunks from ChromaDB (configurable Top-K, default 4).
3. **Injects** the retrieved chunks as context into the LLM prompt.
4. **Generates** an answer using only the retrieved context (no outside knowledge).
5. **Cites** each source document with filename and page number.

### Retrieval settings

The sidebar includes retrieval controls:

| Setting | Default | Purpose |
|---------|---------|---------|
| Top-K chunks | 4 | Number of most relevant chunks to retrieve |
| Document filter | All documents | Limit retrieval to a specific PDF |
| Similarity threshold | 1.5 (disabled) | Maximum ChromaDB distance; lower = stricter |

### Source citations

Every RAG answer includes expandable source citations showing:
- Source filename
- Page number
- Relevant excerpt from the chunk

If the answer is not found in the uploaded documents, Nexus AI responds:
> "I could not find that in the uploaded documents."

### Hallucination prevention

The RAG system prompt explicitly instructs the model to:
- Answer using ONLY the retrieved context
- Say when the answer is not present
- Never use outside knowledge to fill gaps
- Never fabricate citations

---

## Setup

### Prerequisites

- Python 3.11+ (developed on 3.13).
- A free Google Gemini API key from <https://aistudio.google.com/app/apikey>.
- Git (optional, for version control).

### 1. Clone or open the project

```powershell
cd "D:\AI chatbot langchain"
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure the API key

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set:

```bash
GOOGLE_API_KEY=your_real_key_here
```

Never commit `.env`; it is already in `.gitignore`.

### 5. Run

```powershell
streamlit run app.py
```

Open the URL Streamlit prints (usually <http://localhost:8501>).

---

## Configuration

All values are optional except `GOOGLE_API_KEY`. They live in `.env` and are
parsed in `config.py`.

| Variable                   | Default                     | Purpose                          |
|----------------------------|-----------------------------|----------------------------------|
| `GOOGLE_API_KEY`           | -                           | Gemini API key (required)        |
| `GEMINI_MODEL`             | `gemini-3.5-flash-lite`     | Default chat model               |
| `GEMINI_EMBEDDING_MODEL`   | `models/gemini-embedding-001` | Embedding model for vector storage |
| `GEMINI_TEMPERATURE`       | `0.4`                       | Default sampling temperature     |
| `GEMINI_MAX_OUTPUT_TOKENS` | `2048`                      | Max generated tokens             |
| `CHUNK_SIZE`               | `1000`                      | Characters per chunk             |
| `CHUNK_OVERLAP`            | `150`                       | Overlap between chunks           |
| `RETRIEVER_K`              | `4`                         | Chunks retrieved per question    |
| `MAX_UPLOAD_MB`            | `25`                        | PDF upload limit                 |

Model availability changes over time. If a model id is rejected, set
`GEMINI_MODEL` to a chat model available to your key (see Google's model list).
`GEMINI_EMBEDDING_MODEL` is configured separately and must be an
embedding-capable model such as `models/gemini-embedding-001`; never point it at
a chat model.

---

## Using the app

1. **Start a chat.** Click `+ New chat` in the sidebar. The first user message
   becomes the conversation title.
2. **Switch models.** Use the model selector; the choice is stored per session.
3. **Tune creativity.** The temperature slider controls sampling.
4. **Choose an assistant.** Pick a personality, difficulty and response language
   in *Assistant*. Use *View active assistant instructions* to inspect the exact
   system prompt, or *Reset to default assistant* to restore the defaults.
5. **Upload a PDF.** In *Documents (RAG)*, choose a PDF and click *Add to
   knowledge base*. It is validated, loaded, chunked, embedded and stored. The
   panel shows its page/chunk counts, extraction status and a text preview, and
   each document has a *Remove this document* action.
6. **Inspect the vector database.** The *Vector database* section shows the
   embedding model, stored chunk count, indexed document names and per-document
   chunk/page counts. Select an indexed document and click *Delete selected
   indexed document* to remove its vectors and database row.
7. **Ask grounded questions.** Turn on *Use documents for answers*. Answers are
   based only on retrieved context and show source chips.
8. **Summarize.** Click *Summarize document(s)* for a structured summary.
9. **Manage.** Rename, delete or clear conversations from the sidebar.
10. **Copy.** Each AI response has a *Copy* button.
11. **Inspect.** Expand *Usage* for token counts and *Errors* for a debug log.

---

## Testing

The unit tests and smoke test never call the Gemini API, so they run without a
key.

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
python scripts/smoke_test.py
```

For a live, structure-only comparison against Gemini (never hardcoded expected
answers):

```powershell
python scripts/evaluate_prompts.py
python scripts/evaluate_prompts.py --structured
```

- `tests/test_database.py` - session/message/document/usage CRUD, single-document
  deletion, preference migrations and cascades.
- `tests/test_document_loader.py` - PDF validation, metadata, empty/corrupt/
  password-protected/scanned-image handling, safe filenames and temp-file
  cleanup.
- `tests/test_text_splitter.py` - chunk settings, overlap and chunk metadata.
- `tests/test_summary.py` - structured summary schema coercion, raw tool-call
  recovery, invalid/malformed output and model-failure propagation.
- `tests/test_summary_ui.py` - multi-document summary input, missing content,
  Gemini failure reporting and invalid structured-response reporting.
- `tests/test_embeddings.py` - embedding configuration, API-key validation and
  configurable model selection using a fake embedding client.
- `tests/test_vector_store.py` - persistent ChromaDB initialization, chunk
  metadata, duplicate rejection, multiple documents, selected deletion and error
  wrapping using deterministic fake embeddings.
- `tests/test_documents_ui.py` - document/vector panel metadata, preview, vector
  statistics and deletion.
- `tests/test_utils.py` - title, byte formatting, message text extraction,
  structured-summary rendering.
- `tests/test_config.py` - settings defaults, API-key detection, model registry
  and directory creation.
- `tests/test_personalities.py` - all five personalities, normalisation and
  dynamic prompt variables.
- `tests/test_prompts.py` - dynamic chat/RAG prompt variables and grounding rules.
- `tests/test_parsers.py` - structured-answer validation and malformed response
  handling.
- `tests/test_chains.py` - streaming accumulation, usage extraction, parser
  chains and personality binding using fake Runnables.
- `tests/test_evaluation.py` - offline prompt evaluation and personality
  comparison using fake Runnables.
- `tests/test_memory.py` - memory, session isolation, preference persistence and
  Streamlit assistant-setting controls.
- `tests/test_rag.py` - collection naming, source de-duplication, context
  formatting, PDF ingestion with fake vectors and per-document index cleanup.
- `tests/test_app_smoke.py` - boots the Streamlit app headless both without a key
  (setup screen) and with a fake key (sidebar renders against a temp database).
- `scripts/smoke_test.py` - imports every module and exercises SQLite, prompts,
  PDF processing, embedding configuration, vector-store helpers and evaluation
  helpers, verifying the environment is wired correctly.

None of these tests call Gemini: model and embedding calls are either not made
or replaced with fakes, so they are safe to run in CI without secrets.

---

## Security and privacy

- **Secrets.** The API key is read from `.env`, which is git-ignored. It is never
  logged or rendered.
- **SQL injection.** All database access uses parameterised queries.
- **XSS.** Chat content is rendered with `st.markdown` (raw HTML disabled). The
  copy button HTML-escapes text before embedding it.
- **Upload safety.** Only PDF files are accepted; the extension, size and
  `%PDF-` magic bytes are validated, path components are stripped from names and
  temporary files are safely named and always removed. Size is capped
  (`MAX_UPLOAD_MB`).
- **Data locality.** Conversations, documents, embeddings, vectors and usage
  stay on disk. Prompts and document text are sent to Google Gemini because that
  is the model provider; no third-party analytics are enabled
  (`gatherUsageStats = false`).
- **Deletion.** Deleting a conversation cascades to its messages and documents,
  and removes its Chroma collection. Deleting one indexed document removes its
  vectors and matching SQLite document rows.

---

## Design decisions

- **SQLite over an ORM.** The schema is small and educational; `sqlite3` shows
  the SQL explicitly while staying dependency-light. An ORM could be added later
  without changing the UI if the repository interface is kept.
- **Per-session Chroma collections.** Simple isolation, clean deletion, and no
  cross-chat retrieval leakage. The trade-off is one collection per session.
- **Stable chunk IDs plus source checks.** Deterministic hashes let Chroma upsert
  safely, while a source-filename check rejects accidental duplicate uploads
  before any vectors are added.
- **Embeddings and storage behind small modules.** `rag/embeddings.py` and
  `rag/vector_store.py` keep API-dependent work testable with fake embeddings and
  temporary Chroma directories.
- **Explicit memory vs `RunnableWithMessageHistory`.** Explicit persistence makes
  multi-session behavior obvious and testable, and pairs naturally with per-
  session retrieval.
- **`prompt | llm` instead of `prompt | llm | StrOutputParser`.** We need raw
  messages to capture `usage_metadata`; `message_text` extracts display text.
- **Chunk size 1000 / overlap 150.** A reasonable default for prose PDFs: large
  enough for coherent context, small enough for precise retrieval.
- **UI-independent core.** Enables reuse (API, CLI) and unit testing without a
  browser.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| "GOOGLE_API_KEY is not set" | Missing/invalid `.env` | Add the key, save, reload |
| 404 / model not found | Model id unavailable to your key | Change `GEMINI_MODEL` |
| Embedding model error | Embedding model retired/region | Set `GEMINI_EMBEDDING_MODEL` to an available embedding-capable model |
| Quota / 429 errors | Free-tier rate limit | Wait and retry; use a lighter model |
| PDF adds 0 chunks | Scanned/image PDF with no text layer | Use a text-based PDF; OCR is not built in, so run OCR separately first |
| "PDF is password-protected" | Encrypted PDF | Remove the password, then upload again |
| "PDF appears to be corrupted" | Damaged/incomplete PDF | Re-export the PDF and retry |
| "OCR is not supported" | The PDF is likely a scan or image-only export | Export a text-based PDF or OCR it with another tool first |
| "already indexed" | Same filename already has vectors | Delete the indexed document, then add it again |
| "Could not parse the generated summary" | Gemini returned malformed/invalid structured fields | Retry; detailed parsing information is logged in the Errors panel |
| "Could not summarize the document" | API quota, network or model error | Check the Errors panel, quota and model configuration |
| "Could not generate embeddings" | Invalid key, quota or embedding model | Check `.env`, `GEMINI_EMBEDDING_MODEL` and quota |
| "Could not open the local ChromaDB" | Corrupt/locked Chroma data | Stop the app, back up and remove `data/chroma/` |
| `chromadb` install issues | Native build mismatch | Upgrade pip; use Python 3.11-3.13 |
| PowerShell blocks venv | Execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Stale data | Old local data | Delete `data/` and restart |

---

## Stage 7: Advanced RAG

Stage 7 upgrades the retrieval and context-preparation pipeline while keeping the Stage 5 ChromaDB vector store and Stage 6 RAG chain intact:

- **Metadata-aware retrieval (`rag/retriever.py`):** Supports filtering by one document (`{"source": name}`), multiple documents (`{"source": {"$in": [...]}}`), or a specific `page_number`, while safely handling chunks with incomplete metadata.
- **Advanced chunking (`rag/text_splitter.py`):** Supports configurable `separators`, attaches deterministic `document_id` metadata, preserves `page`/`page_number`, and removes exact duplicate chunks during splitting.
  - *How chunk size & overlap affect retrieval:* Smaller chunks (e.g., 400–600 chars) give pinpoint matching but can lose surrounding context; larger chunks (e.g., 1000–1500 chars) preserve full ideas but may dilute embedding specificity. Overlap (e.g., 150 chars) prevents sentences from being cut in half across chunk boundaries.
  - *Safe re-indexing procedure:* Changing `CHUNK_SIZE` or `CHUNK_OVERLAP` in `.env` only affects newly uploaded PDFs. Existing ChromaDB collections are never auto-deleted. To re-index an existing PDF with new chunk settings, delete that document in the **Vector database** (or **Documents**) sidebar section and upload it again.
- **Distance-based similarity threshold (`rag/retriever.py`):** ChromaDB returns **L2 distance** scores (lower = closer semantic match; `0.0` = exact match). Distance scores are **not** confidence percentages. When no chunk passes the configured threshold, Nexus AI raises `NoContextError` and shows a clear warning instead of guessing.
- **Duplicate context removal & ranking (`rag/retriever.py`, `nexus/rag_chain.py`):** Removes exact/whitespace-normalized duplicate passages (keeping the lowest distance score and richest metadata), ranks chunks by ascending distance, applies `MAX_CONTEXT_CHARS` (`12,000`), and keeps citations aligned with the chunks actually sent to Gemini.
- **Optional hybrid search (`rag/retriever.py`):** An opt-in sidebar toggle (**Hybrid search (semantic + keyword)**) combines ChromaDB semantic ranking with lightweight lexical overlap via Reciprocal Rank Fusion (RRF), improving exact-term/acronym/code lookups without extra dependencies.
- **Retrieval Debug UI (`ui/chat.py`):** Each RAG answer includes a collapsed **Retrieval Debug** expander showing the query, document filter, Top-K, distance threshold, search mode, retrieved chunk count, distance scores, and excerpts (with API keys redacted).
- **20-question RAG evaluation (`scripts/evaluate_rag.py`):** Offline benchmark comparing Stage 6 baseline vs Stage 7 across direct, multi-chunk, multi-PDF, irrelevant, ambiguous, no-evidence, duplicate, and metadata-filtered queries.

---

## Roadmap

- Web-search tool and a LangChain agent.
- Source page citations with clickable PDF references.
- Async streaming and retry/backoff for transient API errors.
- Export conversation as Markdown/PDF.
- Authentication and multi-user profiles.
- Optional local models via Ollama behind the same core interface.

---

## Learning outcomes

By studying this codebase you can learn to:

- Compose LangChain pipelines with LCEL and understand Runnables.
- Implement streaming and capture usage metadata from Gemini.
- Persist and replay conversation memory across sessions.
- Build a complete RAG pipeline: validate, load, split, embed, store, retrieve,
  generate.
- Design a testable PDF-processing layer with typed errors, metadata and safe
  temporary-file handling.
- Explain embeddings, vector databases and how ChromaDB stores chunks with
  metadata, stable IDs and persistent local storage.
- Use structured output with Pydantic for reliable data extraction.
- Architect a layered Python application (core vs UI) with a SQLite repository.
- Apply practical security hygiene for API keys, uploads and rendering.

---

## License

Released for educational and portfolio use. Add a license of your choice (for
example MIT) before publishing publicly.

# Agentic RAG with MCP

Ask questions about your own documents. An LLM agent decides how to search: it calls retrieval tools exposed by an MCP server, checks what it finds, and retries with a refined query when the evidence is weak. Answers cite the passages they come from.

<!-- Add a screenshot or GIF of the app here, for example: ![App screenshot](assets/screenshot.png) -->

## Features

- **Tool-calling retrieval.** A FastMCP server exposes entity extraction, query refinement, document search and relevance checking. The MCP client lets the LLM discover and call them over several steps.
- **Hybrid search with reranking.** MiniLM embeddings and BM25 are fused with Reciprocal Rank Fusion, then a cross-encoder picks the final passages.
- **Section-aware chunking.** Chunks never cross a heading and keep their section title, which also helps search.
- **Upload your own files.** PDF, Word (.docx), Markdown and text, up to 10 MB each. Text is extracted and indexed on upload, and a document is embedded only once.
- **Choose what to search.** Tick or untick documents per question. The application applies the selection to every search call, and the model never sees that argument, so it cannot widen it.
- **Transparent answers.** The UI shows the agent's tool steps, the retrieved passages and clickable citations.
- **Built-in evaluation.** Measure retrieval and answer quality on questions generated from your own documents.

## How it works

```
Question
   |
mcp_client.py   LLM agent loop (OpenAI-compatible tool calling)
   |  MCP over stdio: list_tools / call_tool
server.py       FastMCP server
   |- extract_entities_tool
   |- refine_query_tool
   |- search_documents ----> retriever.py
   |- check_relevance          |- dense: MiniLM embeddings (top 20)
   '- get_time_with_prefix     |- sparse: BM25 (top 20)
                               |- Reciprocal Rank Fusion (k=60)
                               |- cross-encoder rerank -> top results
                               '- store.py: SQLite (chunks + vectors)
```

The agent usually searches, grades the passages with `check_relevance`, and refines and searches again if the evidence is not enough. It stops after a step limit and answers only from relevant passages. If the documents do not contain the answer, it says so.

## Tech stack

Python, FastMCP, FastAPI, React (Vite), Sentence Transformers, BM25, SQLite, NumPy, pypdf, python-docx.

## Quick start

You need Python 3.11, Node.js 20 or newer, and an API key for any OpenAI-compatible LLM that supports tool calling (OpenAI, Gemini, or a local Ollama model).

```bash
git clone https://github.com/anikettt-cd/agentic-rag-mcp.git
cd agentic-rag-mcp/backend
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # installs PyTorch through sentence-transformers, so it is large
cp .env.example .env               # then add your LLM_API_KEY and LLM_MODEL
```

Start the API (terminal 1, inside `backend/`) and the web UI (terminal 2):

```bash
uvicorn api:app --reload
```

```bash
cd frontend                        # from the repository root
npm install
npm run dev                        # open the address it prints
```

The first run downloads the embedding and reranking models (about 150 MB). Restart the API after changing `.env`.

You can also ask from the command line (inside `backend/`) after putting files in `backend/docs/`:

```bash
python mcp_client.py "What does the design say about security?"
```

## Using the app

1. Add documents in the left panel by dropping files or clicking. Scanned PDFs and password-protected files are rejected with a message.
2. Tick the documents you want searched.
3. Ask a question. Click a citation to highlight its source passage, and expand a step to see the tool arguments.

Uploaded PDF and Word files are converted to text and saved in `backend/docs/` as `<name>.pdf.txt` or `<name>.docx.txt`.

## Configuration

Set these in `.env` (see `.env.example`).

| Variable | Purpose | Default |
|---|---|---|
| `LLM_API_KEY` | Key for your LLM provider | required |
| `LLM_MODEL` | A model that supports tool calling | required |
| `LLM_BASE_URL` | Empty for OpenAI. Gemini: `https://generativelanguage.googleapis.com/v1beta/openai/`. Ollama: `http://localhost:11434/v1` | empty |
| `EMBED_MODEL` | Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| `RERANK_MODEL` | Cross-encoder, or `none` to turn reranking off | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `RETRIEVAL_MODE` | `bm25`, `dense`, `hybrid` or `hybrid_rerank` | `hybrid_rerank` |
| `DOCS_DIR` / `INDEX_DB` | Where documents and the index are stored | `backend/docs`, `backend/data/index.db` |

## API

| Endpoint | Description |
|---|---|
| `POST /ask` | `{"question": "...", "sources": ["file.txt"]}` returns the answer and the agent's trace. `sources` is optional. |
| `GET /documents` | List documents with their passage counts |
| `POST /documents` | Upload a file (multipart field `file`) |
| `DELETE /documents/{name}` | Delete a document and its index entries |

## Evaluation

No hand-written test set is needed. Upload your documents, then run these inside `backend/`:

```bash
python -m evaluation.make_questions       # an LLM writes questions from your documents; each is checked against the source text
python -m evaluation.retrieval_ablation   # hit@5 and MRR for BM25, embeddings, hybrid and hybrid + rerank (no LLM needed)
python -m evaluation.run_eval             # single search vs the agent: hit@5, answer, citation and abstention accuracy
```

Scoring uses plain text matching, not an LLM judge. Generated questions come from the same passages they test, so results are optimistic compared with real users. Skim `evaluation/generated_questions.jsonl` before running, and remove a question only if it is wrong.

<!-- After running the evaluation, add your measured results here as a small table. -->

## Tests

```bash
cd backend
pytest
```

The test suite covers chunking, fusion, search modes, document scoping, the upload API, the agent loop over a real MCP connection, and the evaluation code. It runs offline with built-in stand-in models and a fake LLM, so it needs no API key and does not touch your documents or index.

## Project structure

```
backend/
  api.py            FastAPI app: /ask and document management
  mcp_client.py     MCP client and agent loop
  server.py         FastMCP server with the retrieval tools
  retriever.py      BM25, dense search, RRF fusion, reranking, indexing
  chunker.py        Section-aware chunking
  models.py         Embedding and reranking model loaders
  store.py          SQLite storage for chunks and vectors
  extract.py        Text extraction for PDF and Word uploads
  llm.py            OpenAI-compatible LLM helper
  evaluation/       Question generation, ablation and agent evaluation
  tests/            Test suite
  docs/             Your uploaded documents (not committed)
frontend/           React UI (Vite)
```

## Design notes

- **Why MCP.** A single app does not need it, and plain function calling would give the same answers. MCP makes the tools a standalone service with a standard interface: the client discovers them at runtime, other MCP clients can reuse them, and the models load once in a long-lived server process. The trade-off is an extra process and protocol layer. The API keeps one long-lived connection to it.
- **Index and re-embedding.** Documents are hashed, so only new or changed files are re-embedded. The API and the MCP server share the SQLite index and see each other's changes.
- **Safety of retrieved text.** Prompts tell the model to treat retrieved passages as data, and ids returned by the relevance check are validated against real passages.

## Limitations

- Vectors are searched by brute force with NumPy in memory. This suits thousands of passages, not millions. For more, move the store to PostgreSQL with pgvector.
- PDF section detection is heuristic (numbered and ALL-CAPS headings). Tables and scanned pages are not handled.
- Each question is answered on its own, with no conversation memory.
- The API keeps one MCP connection open. If the server process dies, restart the API.
- Citations are requested by prompt but not verified, and the API has no authentication. Do not expose it publicly as it is.

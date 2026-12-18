# Agentic RAG with MCP

An LLM answers questions over your documents by discovering and calling retrieval tools on a FastMCP server.

    Question -> mcp_client.py (LLM agent loop)
                   |  MCP over stdio: list_tools / call_tool
                server.py (FastMCP)
                   |- extract_entities_tool
                   |- refine_query_tool
                   |- search_documents ----> retriever.py
                   |- check_relevance          |- dense: MiniLM embeddings (top 20)
                   |- get_time_with_prefix     |- sparse: BM25 (top 20)
                                               |- Reciprocal Rank Fusion (k=60)
                                               |- cross-encoder rerank -> top 5
                                               '- store.py: SQLite (chunks + vectors)

Documents are split by section (`chunker.py`), embedded once when they are added, and stored on disk, so a question never re-reads or re-embeds files.

## Run

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt   # includes sentence-transformers, which installs PyTorch (large)
    cp .env.example .env             # fill in key and model
    python mcp_client.py "How many casual leave days do I get?"
    uvicorn api:app --reload         # optional API, docs at /docs
    pytest                           # no API key needed

You can also drop `.md` or `.txt` files straight into `docs/`. The model must support tool calling.

The first run downloads the embedding and reranking models (about 150 MB) and indexes `docs/`. Retrieval settings are in `.env.example`.

## Web UI (React + Vite)
Start the API with `uvicorn api:app --reload`, then in a second terminal:

    cd frontend
    npm install
    npm run dev          # open the URL it prints

The UI shows the answer, the agent's tool calls and the retrieved passages. Click a citation to highlight its source.

## Documents
The left panel of the UI manages the collection:

- **Add documents** by dropping or choosing PDF, Word (.docx), Markdown or text files, up to 10 MB each. Text is extracted at upload and saved in `docs/` as `.txt`, so it is searchable from the next question. A file with the same name is replaced. Scanned PDFs and password-protected files are rejected with a message.
- **Choose what to search** with the checkboxes. The application adds the selection to every search call and hides that argument from the model, so the model cannot widen it.
- **Delete** a document with the x button.

API: `GET /documents`, `POST /documents` (multipart `file`), `DELETE /documents/{name}`, `POST /ask` with an optional `sources` list.

## Evaluation
No hand-written questions needed. Upload your documents in the UI, then:

    python -m evaluation.make_questions       # LLM writes questions from your indexed documents; each one is checked against the source text
    python -m evaluation.retrieval_ablation   # no LLM needed: hit@5 and MRR for BM25, embeddings, hybrid, hybrid + rerank
    python -m evaluation.run_eval             # single search vs agent: hit@5, answer, citation, abstention

Skim `evaluation/generated_questions.jsonl` first and remove a question only if it is wrong. Generated questions are paraphrased but come from the same passages they test, so results are optimistic compared with real users. You can also write your own questions in the same file format (`expected_doc`, `evidence`, `must_contain`; `"answerable": false` for ones the documents cannot answer). Scoring is plain text matching, not an LLM judge.

## Design decisions
- The model chooses the tools, so a weak search can be refined and retried.
- A step limit stops endless loops; the last step forces an answer.
- Relevance grading takes chunk ids, so the model cannot alter the evidence, and invented ids are dropped.
- Tool errors go back to the model so it can recover.

## Limitations
- Vectors are brute-forced with NumPy in memory: fine for thousands of passages, not millions. For more, move the store to PostgreSQL with pgvector.
- PDF section detection is heuristic (numbered and ALL-CAPS headings); tables and scanned pages are not handled.
- The API keeps one MCP connection open. If the server process dies, restart the API.
- Citations and grounding are requested by prompt, not verified. The API has no authentication.

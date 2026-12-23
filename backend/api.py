"""HTTP interface: uvicorn api:app --reload"""
import asyncio
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from extract import UPLOAD_TYPES, extract_text
from mcp_client import connect, run_agent
from retriever import SUPPORTED, docs_path, get_retriever

MAX_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    # One long-lived MCP connection: the models load once, not on every question.
    async with connect() as mcp:
        app.state.mcp = mcp
        yield


app = FastAPI(title="Agentic RAG with MCP", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    sources: list[str] | None = Field(default=None, min_length=1)  # None = search every document


@app.post("/ask")
async def ask(body: Question):
    try:
        return await run_agent(body.question, scope=body.sources, mcp=getattr(app.state, "mcp", None))
    except Exception:
        logging.exception("Agent run failed")
        raise HTTPException(502, "The agent could not finish. Check the server log and your .env settings.")


def library() -> list[Path]:
    root = docs_path()
    return sorted(p for p in root.glob("*") if p.is_file() and p.suffix.lower() in SUPPORTED) if root.exists() else []


@app.get("/documents")
def list_documents():
    counts = get_retriever().store.counts()
    return [{"name": p.name, "size": p.stat().st_size, "chunks": counts.get(p.name, 0)} for p in library()]


@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile):
    name = re.sub(r"[^\w.\- ]", "_", Path(file.filename or "").name).strip()
    if Path(name).suffix.lower() not in UPLOAD_TYPES or not Path(name).stem.strip("."):
        raise HTTPException(415, "Upload a PDF, Word (.docx), Markdown or text file.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 10 MB.")
    try:
        text = extract_text(name, data)
    except ValueError as error:
        raise HTTPException(422, str(error))
    stored = name if Path(name).suffix.lower() in SUPPORTED else f"{name}.txt"
    root = docs_path()
    root.mkdir(parents=True, exist_ok=True)
    (root / stored).write_text(text, encoding="utf-8")
    try:
        await asyncio.to_thread(get_retriever().sync)  # chunk, embed and store
    except Exception:
        logging.exception("Indexing failed")
        (root / stored).unlink(missing_ok=True)
        raise HTTPException(500, "Indexing failed. Check the embedding model settings in .env and the server log.")
    return {"name": stored, "chunks": get_retriever().store.counts().get(stored, 0)}


@app.delete("/documents/{name}", status_code=204)
async def delete_document(name: str):
    for path in library():  # match against real files; never build a path from user input
        if path.name == name:
            path.unlink()
            await asyncio.to_thread(get_retriever().sync)
            return
    raise HTTPException(404, "Document not found.")

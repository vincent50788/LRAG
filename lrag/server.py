"""The API server: a long-running process that keeps the models in memory and serves the RAG pipeline over HTTP.

    GET  /         Redirects to /docs, the interactive API docs. Needs no key.
    GET  /health   Is the server up? How many chunks are in the index? Needs no key.
    POST /search   {"question", "k"?}       The best chunks. Does not call the LLM.
    POST /ask      {"question", "stream"?}  The answer from Gemini, as one JSON object or as server-sent events.
    POST /index    Rebuild the index from data/*.md.

The command line loads the models again on each run. This server loads them once, before it accepts requests.
Run one worker process only. Each worker would load its own copy of the models, and the lock below works in one process only.
"""
import json
import os
import secrets
import threading
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, HTTPException
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator

from . import llm, pipeline, rerank, vector_store
from .config import API_KEY, CANDIDATES, RERANK, TOP_K

# One lock for the models and the index. FastAPI runs these `def` endpoints in a thread pool.
# Without the lock, a search can run while /index deletes the index folder.
# ponytail: Searches run one at a time. The lock is not held while Gemini answers.
_lock = threading.Lock()
_chunks = 0  # The size of the index, for /health. /health must not open Chroma: during a rebuild, that breaks the new index.


@asynccontextmanager
async def lifespan(_app):
    """Run before the first request: load the models, and build the index if there is none.
    The first start downloads the models, so it can take several minutes. If this fails, the server exits."""
    vector_store.warm_up()
    if RERANK:
        rerank.warm_up()
    global _chunks
    _chunks = vector_store.count() or pipeline.build_index()
    yield


def check_key(key: str | None = Depends(APIKeyHeader(name="X-API-Key", auto_error=False))):
    if API_KEY and not secrets.compare_digest((key or "").encode(), API_KEY.encode()):
        raise HTTPException(401, "Missing or wrong X-API-Key header.")


class Question(BaseModel):
    question: str = Field(max_length=2000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("The question is empty.")
        return v.strip()


class SearchRequest(Question):
    k: int = Field(TOP_K, ge=1, le=CANDIDATES)


class AskRequest(Question):
    stream: bool = False


class Chunk(BaseModel):
    score: float
    source: str
    text: str


class SearchResponse(BaseModel):
    results: list[Chunk]


class AskResponse(BaseModel):
    answer: str
    model: str
    sources: list[Chunk]


class IndexResponse(BaseModel):
    chunks: int


class HealthResponse(BaseModel):
    status: str
    chunks: int


app = FastAPI(title="LRAG", description="A local RAG system for an employee handbook.", lifespan=lifespan)
api = APIRouter(dependencies=[Depends(check_key)])


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> HealthResponse:
    # No lock: the health check must answer while a long search or index runs.
    return HealthResponse(status="ok", chunks=_chunks)


def _search(question, k):
    with _lock:
        if vector_store.count() == 0:
            raise HTTPException(503, "There is no index. Call POST /index.")
        hits = pipeline.search(question, k)
    return hits, [Chunk(score=s, source=c["source"], text=c["text"]) for s, c in hits]


@api.post("/search")
def search(req: SearchRequest) -> SearchResponse:
    return SearchResponse(results=_search(req.question, req.k)[1])


def _event(name, data):
    """One server-sent event. JSON keeps newlines in the text from breaking the event format."""
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def _events(question, context, sources):
    yield _event("sources", [s.model_dump() for s in sources])
    model = None
    try:
        for model, text in llm.stream(question, context):
            yield _event("token", {"text": text})
        yield _event("done", {"model": model})
    except llm.LLMError as e:  # The HTTP status is already 200. Report the error as an event.
        yield _event("error", {"detail": str(e)})


@api.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):  # The Gemini client reads either name.
        raise HTTPException(503, "GEMINI_API_KEY is not set on the server.")
    hits, sources = _search(req.question, TOP_K)
    context = pipeline.make_context(hits)
    if req.stream:
        return StreamingResponse(_events(req.question, context, sources), media_type="text/event-stream")
    try:
        parts = list(llm.stream(req.question, context))
    except llm.LLMError as e:
        raise HTTPException(502, str(e)) from e
    if not parts:
        raise HTTPException(502, "The model returned no answer.")
    return AskResponse(answer="".join(t for _, t in parts), model=parts[-1][0], sources=sources)


@api.post("/index")
def index() -> IndexResponse:
    global _chunks
    with _lock:
        try:
            _chunks = pipeline.build_index()
        except ValueError as e:  # No chunks. The old index is still there.
            raise HTTPException(409, str(e)) from e
        except Exception:
            _chunks = 0  # The old index can be gone.
            raise
        return IndexResponse(chunks=_chunks)


app.include_router(api)

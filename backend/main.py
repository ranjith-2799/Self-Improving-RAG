# =============================================================================
#  Self-Improving RAG Pipeline
#  Phases 1-2 - Ingestion + RAG Core Pipeline
#  File   : main.py
#  Layer  : MAIN   (API endpoints / application entry point)
# -----------------------------------------------------------------------------
#  Project layered flow:  main.py -> controller.py -> database.py -> helper.py
#
#  main.py defines the FastAPI application and its HTTP endpoints. Each endpoint
#  immediately hands control to the controller layer; it contains no business
#  logic or database access of its own.
#
#  It also owns the application lifecycle (ASGI lifespan): the DB connection
#  pool is created on startup, the embedding model / cross-encoder re-ranker /
#  Groq client are warm-loaded, and the pool is closed on shutdown.
#
#  Endpoints (this file contains API endpoints + app setup ONLY; all validation
#  lives in controller.py, all DB access in database.py, all utilities in
#  helper.py):
#    * GET  /                 -> basic API metadata (liveness).
#    * GET  /health           -> prerequisite status.
#    * POST /upload           -> ingest a document (file + corpus).      [P1]
#    * GET  /documents        -> list ingested documents.                [P1]
#    * GET  /documents/{id}   -> fetch one document by id.               [P1]
#    * POST /query            -> run the RAG pipeline for a question.    [P2]
#    * POST /feedback         -> record thumbs up/down for a query (F7). [P2]
# =============================================================================

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import controller
import database
import helper
from helper import get_cross_encoder, get_embedding_model, get_groq_client, get_logger

log = get_logger(__name__)

# Vite dev server origin — CORS is required so the React frontend (Phase 1+)
# can call this API from the browser during development.
ALLOWED_ORIGINS = ["http://localhost:5173"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage startup/shutdown resources for the application.

    On startup the database connection pool is created and the heavy singletons
    (embedding model, cross-encoder re-ranker, Groq client) are warm-loaded so
    the first /query request is not penalised by a cold load. On shutdown the
    pool is closed.

    Every startup step is best-effort: if the database is unreachable or a model
    fails to load, we log the error but still let the app boot, so ``GET /health``
    can report the problem instead of the server failing to start.
    """
    # --- startup ---
    try:
        database.init_pool()
    except Exception as exc:  # noqa: BLE001 - never block startup on DB issues
        log.error("DB pool init failed at startup (continuing): %s", exc)

    try:
        # Warm-load the singleton embedding model (asserts 384-dim internally).
        get_embedding_model()
    except Exception as exc:  # noqa: BLE001 - never block startup on model issues
        log.error("Embedding model load failed at startup (continuing): %s", exc)

    try:
        # Warm-load the cross-encoder re-ranker (Phase 2).
        get_cross_encoder()
    except Exception as exc:  # noqa: BLE001
        log.error("Cross-encoder load failed at startup (continuing): %s", exc)

    try:
        # Warm-init the Groq client (Phase 2) so the first generation is fast.
        get_groq_client()
    except Exception as exc:  # noqa: BLE001
        log.error("Groq client init failed at startup (continuing): %s", exc)

    yield

    # --- shutdown ---
    database.close_pool()


app = FastAPI(
    title="Self-Improving RAG Pipeline API",
    description="Backend API for the Self-Improving RAG Pipeline (Phase 1).",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["system"])
def root() -> dict:
    """Liveness endpoint returning basic API metadata."""
    return {
        "name": "Self-Improving RAG Pipeline API",
        "version": app.version,
        "phase": "Phase 1 - Foundation & Document Ingestion",
        "status": "running",
    }


@app.get("/health", tags=["system"])
def health() -> JSONResponse:
    """Health endpoint reporting Phase 1 prerequisite status.

    Delegates to :func:`controller.verify_prerequisites`. Returns HTTP 200 when
    every check passes, otherwise HTTP 503 (Service Unavailable) with the full
    per-check breakdown in the body.
    """
    report = controller.verify_prerequisites()
    status_code = 200 if report["ok"] else 503
    return JSONResponse(status_code=status_code, content=report)


@app.post("/upload", tags=["ingestion"])
async def upload_document(
    file: UploadFile = File(...),
    corpus: str = Form(...),
    chunk_strategy: str = Form(helper.DEFAULT_CHUNK_STRATEGY),
    chunk_size: int = Form(helper.DEFAULT_CHUNK_SIZE),
    chunk_overlap: int = Form(helper.DEFAULT_CHUNK_OVERLAP),
) -> dict:
    """Ingest an uploaded document into a corpus.

    Reads the uploaded file bytes and hands them to
    :func:`controller.ingest_document` (validation + pipeline).

    Status codes:
        * 400 - request/validation error (empty file, bad corpus/type, ...).
        * 200 - the upload was processed; the body's ``status`` field is
          ``indexed`` on success or ``failed`` if the document could not be
          parsed (e.g. a scanned PDF). Either way the outcome is recorded.
    """
    # Reading the upload is an endpoint concern; do it here, then delegate.
    try:
        data = await file.read()
    except Exception as exc:  # client disconnect, corrupt multipart, ...
        log.error("Could not read uploaded file '%s': %s", file.filename, exc)
        raise HTTPException(status_code=400, detail=f"Could not read uploaded file: {exc}")

    result = controller.ingest_document(
        data=data,
        filename=file.filename or "",
        corpus=corpus,
        file_type=None,  # inferred from the filename by the controller
        chunk_strategy=chunk_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        replace_existing=True,
    )

    # A validation failure (no pipeline status) -> 400. A processing failure
    # still carries a 'status' and is returned as 200 so the UI can show it.
    if not result.get("ok") and "status" not in result:
        raise HTTPException(status_code=400, detail=result.get("error", "Invalid upload"))

    return result


@app.get("/documents", tags=["documents"])
def list_documents() -> dict:
    """List all ingested documents (newest first)."""
    result = controller.list_documents()
    if not result.get("ok"):
        raise HTTPException(status_code=500, detail=result.get("error", "Internal error"))
    return result


@app.get("/documents/{doc_id}", tags=["documents"])
def get_document(doc_id: str) -> dict:
    """Fetch a single document by its id.

    Returns 400 for a malformed id, 404 when the document does not exist.
    """
    result = controller.get_document(doc_id)
    if result.get("invalid"):
        raise HTTPException(status_code=400, detail=result["error"])
    if result.get("not_found"):
        raise HTTPException(status_code=404, detail=result["error"])
    if not result.get("ok"):
        raise HTTPException(status_code=500, detail=result.get("error", "Internal error"))
    return result


# -----------------------------------------------------------------------------
# Phase 2 request models
# -----------------------------------------------------------------------------
class QueryRequest(BaseModel):
    """Request body for ``POST /query`` (the RAG pipeline)."""

    question: str = Field(..., description="The user question")
    filters: Optional[Dict[str, Any]] = Field(
        default=None, description="F3 filters: corpus / file_type / date_from / date_to"
    )
    rewrite_enabled: bool = Field(default=False, description="F1: enable query rewriting / HyDE")
    rewrite_method: str = Field(default="rewrite", description="'rewrite' or 'hyde'")
    alpha: float = Field(default=helper.DEFAULT_ALPHA, description="Semantic vs keyword weight [0,1]")
    top_k: int = Field(default=controller.DEFAULT_TOP_K, description="Chunks kept after re-ranking")
    threshold: float = Field(
        default=controller.DEFAULT_RERANK_THRESHOLD, description="F2 refusal threshold"
    )
    config_id: Optional[str] = Field(default=None, description="Active retrieval config (Phase 5)")
    use_cache: bool = Field(default=True, description="F8: read/write the response cache")
    history: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="Prior turns for sliding-window conversation memory"
    )


class FeedbackRequest(BaseModel):
    """Request body for ``POST /feedback`` (F7)."""

    query_id: str = Field(..., description="The query being rated")
    rating: str = Field(..., description="'up' or 'down'")
    comment: Optional[str] = Field(default=None, description="Optional free-text comment")


# -----------------------------------------------------------------------------
# Phase 2 endpoints
# -----------------------------------------------------------------------------
@app.post("/query", tags=["rag"])
def query(request: QueryRequest) -> JSONResponse:
    """Run the full RAG pipeline for a question.

    Delegates to :func:`controller.run_query`. A refusal (F2) is a successful
    response (HTTP 200, ``refused: true``). Status-code mapping on failure:
    validation -> 400, generation (LLM) -> 502, anything else -> 500.
    """
    result = controller.run_query(
        request.question,
        filters=request.filters,
        rewrite_enabled=request.rewrite_enabled,
        rewrite_method=request.rewrite_method,
        alpha=request.alpha,
        top_k=request.top_k,
        threshold=request.threshold,
        config_id=request.config_id,
        use_cache=request.use_cache,
        history=request.history,
    )

    if result.get("ok"):
        return JSONResponse(status_code=200, content=result)

    stage = result.get("stage")
    detail = result.get("error", "query pipeline failed")
    if stage == "validation":
        raise HTTPException(status_code=400, detail=detail)
    if stage == "generation":
        raise HTTPException(status_code=502, detail=detail)  # upstream LLM failure
    raise HTTPException(status_code=500, detail=detail)


@app.post("/feedback", tags=["rag"])
def feedback(request: FeedbackRequest) -> dict:
    """Record a thumbs up/down rating for a query (F7).

    Delegates to :func:`controller.submit_feedback`. Status mapping: invalid
    input -> 400, unknown query -> 404, unexpected error -> 500.
    """
    result = controller.submit_feedback(request.query_id, request.rating, request.comment)
    if result.get("ok"):
        return result
    if result.get("invalid"):
        raise HTTPException(status_code=400, detail=result["error"])
    if result.get("not_found"):
        raise HTTPException(status_code=404, detail=result["error"])
    raise HTTPException(status_code=500, detail=result.get("error", "Internal error"))

# =============================================================================
#  Self-Improving RAG Pipeline
#  Phase 1 - Foundation & Document Ingestion
#  File   : main.py
#  Layer  : MAIN   (API endpoints / application entry point)
# -----------------------------------------------------------------------------
#  Project layered flow:  main.py -> controller.py -> database.py -> helper.py
#
#  main.py defines the FastAPI application and its HTTP endpoints. Each endpoint
#  immediately hands control to the controller layer; it contains no business
#  logic or database access of its own.
#
#  It also owns the application lifecycle: the database connection pool is
#  created on startup and closed on shutdown via an ASGI lifespan handler.
#
#  Endpoints:
#    * GET  /                 -> basic API metadata (liveness).
#    * GET  /health           -> Phase 1 prerequisite status.
#    * POST /upload           -> ingest a document (file + corpus).
#    * GET  /documents        -> list ingested documents.
#    * GET  /documents/{id}   -> fetch one document by id.
#    * `python main.py`       -> run the prerequisite check once from the CLI.
# =============================================================================

from __future__ import annotations

import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import controller
import database
import helper
from helper import get_embedding_model, get_logger

log = get_logger(__name__)

# Vite dev server origin — CORS is required so the React frontend (Phase 1+)
# can call this API from the browser during development.
ALLOWED_ORIGINS = ["http://localhost:5173"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage startup/shutdown resources for the application.

    On startup the database connection pool is created and the embedding model
    is warm-loaded (so the first upload request is not penalised by a cold
    model load). On shutdown the pool is closed.

    Both startup steps are best-effort: if the database is unreachable or the
    model fails to load, we log the error but still let the app boot, so
    ``GET /health`` can report the problem instead of the server failing to
    start.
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


def _run_cli_check() -> int:
    """Run the prerequisite check once and print a readable summary.

    Returns:
        Process exit code: ``0`` if all checks passed, ``1`` otherwise.
    """
    log.info("Running Phase 1 prerequisite verification...")
    report = controller.verify_prerequisites()

    print("\n=== Phase 1 Prerequisite Check ===")
    for check in report["checks"]:
        symbol = "PASS" if check["passed"] else "FAIL"
        print(f"  [{symbol}] {check['name']:<16} {check['message']}")
    print("==================================")
    print("RESULT:", "ALL PREREQUISITES MET" if report["ok"] else "PREREQUISITES NOT MET")
    print()

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    # Allows: `python main.py`  for a quick, server-less verification.
    sys.exit(_run_cli_check())

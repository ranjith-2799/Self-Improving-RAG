# =============================================================================
#  Self-Improving RAG Pipeline
#  Phase 1 - Foundation & Document Ingestion
#  File   : controller.py
#  Layer  : CONTROLLER   (validation & orchestration)
# -----------------------------------------------------------------------------
#  Project layered flow:  main.py -> controller.py -> database.py -> helper.py
#
#  The controller receives control from main.py, performs validation /
#  orchestration, and delegates the actual work to database.py (which in turn
#  uses helper.py). It never talks to the database driver directly.
#
#  Task 1 scope: verify_prerequisites() runs every Phase 1 prerequisite check
#  and returns a structured, JSON-serialisable report. It NEVER raises to the
#  caller — each failure is captured and reported so main.py can present a
#  complete picture.
# =============================================================================

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional

import database
import helper
from helper import ConfigError, get_logger, load_settings

log = get_logger(__name__)

# Tables that migration 001 must create, with the column count we expect.
_EXPECTED_TABLES = {"documents": 13, "chunks": 11}

# Ingestion validation limits (controller-level, user-facing).
VALID_CORPORA = ("banking", "medical", "technical")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB — generous for the MVP corpora

# Corpus subfolder -> corpus label, for bulk ingestion of the corpus/ tree.
CORPUS_DIRECTORIES = {
    "corpus_a_banking": "banking",
    "corpus_b_medical": "medical",
    "corpus_c_technical": "technical",
}

# ---- Phase 2 query pipeline defaults (validation & tuning) ------------------
DEFAULT_TOP_K = 5                       # chunks kept after re-ranking
DEFAULT_RERANK_THRESHOLD = 0.0          # F2: refuse if best rerank score < this
DEFAULT_LIMIT_PER_SIDE = 30             # semantic/keyword candidates per side
MAX_QUESTION_CHARS = 2000               # reject absurdly long questions
MAX_HISTORY_TURNS = 3                   # sliding-window conversation memory
MAX_COMMENT_CHARS = 2000                # feedback comment cap
# Safe response returned when the F2 refusal fallback fires.
REFUSAL_MESSAGE = (
    "I could not find an answer to that in the provided documents."
)


# -----------------------------------------------------------------------------
# Small helpers to build a consistent report structure.
# -----------------------------------------------------------------------------
def _check(name: str, passed: bool, message: str) -> Dict[str, Any]:
    """Build a single check-result entry."""
    return {"name": name, "passed": passed, "message": message}


def _report(ok: bool, checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build the overall report envelope."""
    return {"ok": ok, "checks": checks}


def verify_prerequisites() -> Dict[str, Any]:
    """Run all Phase 1 prerequisite checks and return a structured report.

    Checks performed, in order:
        1. ``config``          - the ``.env`` file loads and required vars exist.
        2. ``db_connectivity`` - a connection opens and ``SELECT 1`` succeeds.
        3. ``pgvector``        - the ``vector`` extension is enabled.

    The database connection is opened once and reused for checks 2 and 3, then
    always closed in a ``finally`` block.

    Returns:
        A dict of the form::

            {
              "ok": bool,                       # True only if ALL checks pass
              "checks": [
                 {"name": str, "passed": bool, "message": str},
                 ...
              ]
            }
    """
    checks: List[Dict[str, Any]] = []

    # --- Check 1: configuration -------------------------------------------
    # Without valid config we cannot even attempt a connection, so this is a
    # hard stop that returns early.
    try:
        settings = load_settings()
        checks.append(
            _check("config", True, f"Loaded settings for {settings.safe_summary()}")
        )
    except ConfigError as exc:
        log.error("Configuration check failed: %s", exc)
        checks.append(_check("config", False, str(exc)))
        return _report(False, checks)

    # --- Checks 2 & 3: database connectivity + pgvector -------------------
    # A single pooled connection is borrowed for both checks and automatically
    # returned to the pool by the context manager.
    overall_ok = True
    try:
        with database.get_db_connection() as conn:
            # Check 2: SELECT 1
            try:
                if database.check_select_one(conn):
                    checks.append(_check("db_connectivity", True, "SELECT 1 succeeded"))
                else:
                    overall_ok = False
                    checks.append(
                        _check("db_connectivity", False, "SELECT 1 returned an unexpected result")
                    )
            except Exception as exc:  # driver-level query failure
                overall_ok = False
                log.error("SELECT 1 failed: %s", exc)
                checks.append(_check("db_connectivity", False, f"SELECT 1 failed: {exc}"))

            # Check 3: pgvector enabled
            try:
                if database.check_pgvector(conn):
                    checks.append(_check("pgvector", True, "vector extension is enabled"))
                else:
                    overall_ok = False
                    checks.append(
                        _check(
                            "pgvector",
                            False,
                            "vector extension NOT enabled. Run in Supabase SQL editor: "
                            "create extension if not exists vector;",
                        )
                    )
            except Exception as exc:
                overall_ok = False
                log.error("pgvector check failed: %s", exc)
                checks.append(_check("pgvector", False, f"pgvector check failed: {exc}"))

    except Exception as exc:
        # Connection itself failed -> checks 2 and 3 cannot run.
        overall_ok = False
        log.error("Database connection failed: %s", exc)
        checks.append(_check("db_connectivity", False, f"Could not connect: {exc}"))
        checks.append(_check("pgvector", False, "Skipped (no database connection)"))

    return _report(overall_ok, checks)


def _read_and_apply_sql(sql_path: str, checks: List[Dict[str, Any]]) -> bool:
    """Read a ``.sql`` file and apply it, appending 'read' and 'apply' checks.

    Shared by :func:`apply_migration` (tables) and
    :func:`apply_index_migration` (indexes) so the read/apply logic lives once.

    Args:
        sql_path: Path to the ``.sql`` file.
        checks:   The running list of check-result entries to append to.

    Returns:
        ``True`` if the file was read and applied successfully (safe to proceed
        to verification), otherwise ``False``.
    """
    # Edge cases: missing path, path is a directory, empty/whitespace file,
    # unreadable file (permissions / encoding).
    if not os.path.isfile(sql_path):
        checks.append(_check("read", False, f"Migration file not found: {sql_path}"))
        return False
    try:
        with open(sql_path, "r", encoding="utf-8") as handle:
            sql_text = handle.read()
    except OSError as exc:
        log.error("Could not read migration file: %s", exc)
        checks.append(_check("read", False, f"Could not read file: {exc}"))
        return False

    if not sql_text.strip():
        checks.append(_check("read", False, "Migration file is empty"))
        return False
    checks.append(
        _check("read", True, f"Read {len(sql_text)} chars from {os.path.basename(sql_path)}")
    )

    label = os.path.basename(sql_path)
    try:
        database.run_migration(sql_text, label=label)
        checks.append(_check("apply", True, f"Applied migration '{label}'"))
        return True
    except Exception as exc:
        log.error("Migration apply failed: %s", exc)
        checks.append(_check("apply", False, f"Apply failed: {exc}"))
        return False


def apply_migration(
    sql_path: str,
    expected_tables: Optional[Dict[str, int]] = None,
    expected_indexes: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """Apply a versioned SQL migration file and verify the resulting schema.

    Steps:
        1. ``read``   - validate the path exists, is a file, and is non-empty.
        2. ``apply``  - run the SQL atomically via :func:`database.run_migration`.
        3. ``verify`` - confirm the expected tables exist with the right column
           counts, and (optionally) that the expected indexes are present.

    Like :func:`verify_prerequisites`, this never raises to the caller; every
    failure is captured in the returned report.

    Args:
        sql_path: Path to the ``.sql`` migration file.
        expected_tables: Mapping of ``table_name -> expected column count`` to
            verify. Defaults to the Phase 1 tables (:data:`_EXPECTED_TABLES`).
        expected_indexes: Optional mapping of ``table_name -> [index_name, ...]``
            to also verify (e.g. for a migration that creates tables + indexes).

    Returns:
        A report dict: ``{"ok": bool, "checks": [{name, passed, message}, ...]}``.
    """
    tables_to_check = expected_tables if expected_tables is not None else _EXPECTED_TABLES

    checks: List[Dict[str, Any]] = []

    # --- Steps 1 & 2: read + apply the migration file --------------------
    if not _read_and_apply_sql(sql_path, checks):
        return _report(False, checks)

    # --- Step 3: verify the expected tables (and indexes) now exist -------
    overall_ok = True
    try:
        with database.get_db_connection() as conn:
            for table, expected_cols in tables_to_check.items():
                columns = database.get_table_columns(conn, table)
                if not columns:
                    overall_ok = False
                    checks.append(_check(f"verify:{table}", False, "Table does not exist"))
                elif len(columns) != expected_cols:
                    # Not fatal, but worth surfacing (schema drift).
                    checks.append(
                        _check(
                            f"verify:{table}",
                            True,
                            f"Exists with {len(columns)} columns (expected {expected_cols})",
                        )
                    )
                else:
                    checks.append(
                        _check(f"verify:{table}", True, f"Exists with {len(columns)} columns")
                    )

            # Optional index verification for schema+index migrations.
            if expected_indexes:
                for table, index_names in expected_indexes.items():
                    existing = set(database.get_indexes(conn, table))
                    for index_name in index_names:
                        if index_name in existing:
                            checks.append(
                                _check(f"verify:{index_name}", True, f"Index present on '{table}'")
                            )
                        else:
                            overall_ok = False
                            checks.append(
                                _check(f"verify:{index_name}", False, f"Index missing on '{table}'")
                            )
    except Exception as exc:
        overall_ok = False
        log.error("Schema verification failed: %s", exc)
        checks.append(_check("verify", False, f"Verification error: {exc}"))

    return _report(overall_ok, checks)


def apply_index_migration(
    sql_path: str, expected_indexes: Dict[str, List[str]]
) -> Dict[str, Any]:
    """Apply an index migration file and verify the expected indexes exist.

    Steps:
        1. ``read``   - validate the path exists, is a file, and is non-empty.
        2. ``apply``  - run the SQL atomically via :func:`database.run_migration`.
        3. ``verify`` - confirm each expected index is present on its table.

    Never raises to the caller; every failure is captured in the report.

    Args:
        sql_path: Path to the ``.sql`` index-migration file.
        expected_indexes: Mapping of ``table_name -> [index_name, ...]`` that the
            migration is expected to create.

    Returns:
        A report dict: ``{"ok": bool, "checks": [{name, passed, message}, ...]}``.
    """
    checks: List[Dict[str, Any]] = []

    # --- Steps 1 & 2: read + apply the migration file --------------------
    if not _read_and_apply_sql(sql_path, checks):
        return _report(False, checks)

    # --- Step 3: verify each expected index now exists -------------------
    overall_ok = True
    try:
        with database.get_db_connection() as conn:
            for table, index_names in expected_indexes.items():
                # Fetch the table's indexes once, then check each expected name.
                existing = set(database.get_indexes(conn, table))
                for index_name in index_names:
                    if index_name in existing:
                        checks.append(
                            _check(f"verify:{index_name}", True, f"Index present on '{table}'")
                        )
                    else:
                        overall_ok = False
                        checks.append(
                            _check(
                                f"verify:{index_name}",
                                False,
                                f"Index missing on '{table}'",
                            )
                        )
    except Exception as exc:
        overall_ok = False
        log.error("Index verification failed: %s", exc)
        checks.append(_check("verify", False, f"Verification error: {exc}"))

    return _report(overall_ok, checks)


# -----------------------------------------------------------------------------
# Document ingestion (validation -> database orchestrator)
# -----------------------------------------------------------------------------
def ingest_document(
    *,
    data: bytes,
    filename: str,
    corpus: str,
    file_type: Optional[str] = None,
    chunk_strategy: str = helper.DEFAULT_CHUNK_STRATEGY,
    chunk_size: int = helper.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = helper.DEFAULT_CHUNK_OVERLAP,
    replace_existing: bool = True,
) -> Dict[str, Any]:
    """Validate an upload, then run the database ingestion pipeline.

    This is the CONTROLLER-layer entry point used by the ``POST /upload``
    endpoint (Task 9). It performs all user-facing validation with clear error
    messages, sanitises the filename, then delegates the heavy lifting to
    :func:`database.ingest_document`.

    Args:
        data: Raw file bytes.
        filename: Raw (untrusted) filename from the client.
        corpus: Requested corpus (banking/medical/technical).
        file_type: Optional explicit type; inferred from the filename if omitted.
        chunk_strategy/chunk_size/chunk_overlap: Chunking configuration.
        replace_existing: Replace a prior upload of the same name in the corpus.

    Returns:
        A result dict. On a validation failure:
        ``{"ok": False, "error": "..."}``. Otherwise the database result plus an
        ``"ok"`` flag that is True only when ``status == "indexed"``.
    """
    # --- validation (edge cases with clear messages) ---------------------
    if not data:
        return {"ok": False, "error": "File is empty (0 bytes)"}

    if len(data) > MAX_UPLOAD_BYTES:
        return {
            "ok": False,
            "error": f"File too large: {len(data)} bytes (max {MAX_UPLOAD_BYTES}).",
        }

    if corpus not in VALID_CORPORA:
        return {
            "ok": False,
            "error": f"Invalid corpus '{corpus}'. Expected one of {VALID_CORPORA}.",
        }

    safe_name = helper.sanitize_filename(filename)
    if not safe_name:
        return {"ok": False, "error": "Invalid or empty filename."}

    # Infer the file type from the (sanitised) name if not supplied.
    resolved_type = (file_type or helper.infer_file_type(safe_name)).lower().lstrip(".")
    if resolved_type not in helper.SUPPORTED_FILE_TYPES:
        return {
            "ok": False,
            "error": (
                f"Unsupported file type '{resolved_type or 'unknown'}'. "
                f"Expected one of {helper.SUPPORTED_FILE_TYPES}."
            ),
        }

    # --- delegate to the database orchestrator ---------------------------
    try:
        result = database.ingest_document(
            data=data,
            filename=safe_name,
            corpus=corpus,
            file_type=resolved_type,
            chunk_strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            replace_existing=replace_existing,
        )
    except Exception as exc:
        # Infrastructure failure (connection / cleanup / pending insert).
        log.error("Ingestion infrastructure error for '%s': %s", safe_name, exc)
        return {"ok": False, "error": f"Ingestion error: {exc}"}

    # ok is True only when the document was fully indexed.
    result["ok"] = result.get("status") == "indexed"
    return result


def list_documents() -> Dict[str, Any]:
    """Return all ingested documents (newest first) for ``GET /documents``.

    Returns:
        ``{"ok": True, "count": N, "documents": [...]}`` on success, or
        ``{"ok": False, "error": "..."}`` if the database read fails.
    """
    try:
        documents = database.list_documents()
        return {"ok": True, "count": len(documents), "documents": documents}
    except Exception as exc:
        log.error("Failed to list documents: %s", exc)
        return {"ok": False, "error": f"Could not list documents: {exc}"}


def get_document(doc_id: str) -> Dict[str, Any]:
    """Return a single document by id for ``GET /documents/{id}``.

    Validates that ``doc_id`` is a well-formed UUID before querying.

    Returns:
        - ``{"ok": True, "document": {...}}`` when found.
        - ``{"ok": False, "invalid": True, "error": ...}`` for a malformed id.
        - ``{"ok": False, "not_found": True, "error": ...}`` when absent.
        - ``{"ok": False, "error": ...}`` on a database error.
    """
    # Edge case: reject malformed ids before hitting the database.
    try:
        uuid.UUID(str(doc_id))
    except (ValueError, TypeError, AttributeError):
        return {"ok": False, "invalid": True, "error": f"Invalid document id: {doc_id!r}"}

    try:
        document = database.get_document(doc_id)
    except Exception as exc:
        log.error("Failed to fetch document %s: %s", doc_id, exc)
        return {"ok": False, "error": f"Could not fetch document: {exc}"}

    if document is None:
        return {"ok": False, "not_found": True, "error": "Document not found"}
    return {"ok": True, "document": document}


# -----------------------------------------------------------------------------
# Bulk corpus ingestion (walks the corpus/ folders)
# -----------------------------------------------------------------------------
def _default_corpus_base() -> str:
    """Return the default corpus base directory (``<repo>/corpus``).

    backend/ -> parent (code/) -> corpus/.
    """
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(backend_dir), "corpus")


def ingest_corpus_directory(
    directory: str,
    corpus: str,
    *,
    chunk_strategy: str = helper.DEFAULT_CHUNK_STRATEGY,
    chunk_size: int = helper.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = helper.DEFAULT_CHUNK_OVERLAP,
    replace_existing: bool = True,
) -> Dict[str, Any]:
    """Ingest every supported file directly inside a single corpus directory.

    Non-recursive: only files in ``directory`` itself are considered, and only
    those whose extension is in :data:`helper.SUPPORTED_FILE_TYPES` (so README
    and other files are skipped).

    Args:
        directory: Path to the corpus subfolder.
        corpus: Corpus label to tag every document with.
        chunk_strategy/chunk_size/chunk_overlap: Chunking configuration.
        replace_existing: Replace prior uploads of the same name.

    Returns:
        A per-corpus report with counts and a per-file breakdown.
    """
    if not os.path.isdir(directory):
        return {"ok": False, "corpus": corpus, "directory": directory,
                "error": "Directory not found"}

    try:
        entries = sorted(os.listdir(directory))
    except OSError as exc:
        return {"ok": False, "corpus": corpus, "directory": directory,
                "error": f"Could not list directory: {exc}"}

    files = [
        name
        for name in entries
        if os.path.isfile(os.path.join(directory, name))
        and helper.infer_file_type(name) in helper.SUPPORTED_FILE_TYPES
    ]

    per_file: List[Dict[str, Any]] = []
    indexed = failed = total_chunks = 0

    for name in files:
        path = os.path.join(directory, name)
        # Edge case: a file that cannot be read at all.
        try:
            with open(path, "rb") as handle:
                data = handle.read()
        except OSError as exc:
            failed += 1
            per_file.append({"filename": name, "status": "failed", "error": f"read error: {exc}"})
            continue

        result = ingest_document(
            data=data,
            filename=name,
            corpus=corpus,
            file_type=None,
            chunk_strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            replace_existing=replace_existing,
        )
        status = result.get("status", "failed" if not result.get("ok") else "indexed")
        if status == "indexed":
            indexed += 1
            total_chunks += result.get("chunk_count", 0)
        else:
            failed += 1
        per_file.append(
            {
                "filename": name,
                "status": status,
                "chunk_count": result.get("chunk_count", 0),
                "error": result.get("error"),
            }
        )

    log.info(
        "Corpus '%s': %d file(s) found, %d indexed, %d failed (%d chunks)",
        corpus, len(files), indexed, failed, total_chunks,
    )
    return {
        "ok": True,
        "corpus": corpus,
        "directory": directory,
        "files_found": len(files),
        "indexed": indexed,
        "failed": failed,
        "total_chunks": total_chunks,
        "files": per_file,
    }


def ingest_all_corpora(
    base_dir: Optional[str] = None,
    *,
    chunk_strategy: str = helper.DEFAULT_CHUNK_STRATEGY,
    chunk_size: int = helper.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = helper.DEFAULT_CHUNK_OVERLAP,
    replace_existing: bool = True,
) -> Dict[str, Any]:
    """Ingest all three corpus subfolders under the corpus base directory.

    Maps each subfolder in :data:`CORPUS_DIRECTORIES` to its corpus label and
    ingests it via :func:`ingest_corpus_directory`.

    Args:
        base_dir: Corpus base directory; defaults to ``<repo>/corpus``.
        chunk_strategy/chunk_size/chunk_overlap: Chunking configuration.
        replace_existing: Replace prior uploads of the same name.

    Returns:
        An aggregated report over all corpora, with per-corpus detail + totals.
    """
    base = base_dir or _default_corpus_base()
    if not os.path.isdir(base):
        return {"ok": False, "error": f"Corpus base directory not found: {base}"}

    corpora: List[Dict[str, Any]] = []
    for subdir, corpus in CORPUS_DIRECTORIES.items():
        path = os.path.join(base, subdir)
        if not os.path.isdir(path):
            corpora.append({"ok": False, "corpus": corpus, "directory": path,
                            "error": "Directory not found"})
            continue
        corpora.append(
            ingest_corpus_directory(
                path, corpus,
                chunk_strategy=chunk_strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                replace_existing=replace_existing,
            )
        )

    totals = {
        "files_found": sum(c.get("files_found", 0) for c in corpora),
        "indexed": sum(c.get("indexed", 0) for c in corpora),
        "failed": sum(c.get("failed", 0) for c in corpora),
        "total_chunks": sum(c.get("total_chunks", 0) for c in corpora),
    }
    log.info(
        "All corpora: %d file(s) found, %d indexed, %d failed (%d chunks)",
        totals["files_found"], totals["indexed"], totals["failed"], totals["total_chunks"],
    )
    return {"ok": True, "base_dir": base, "corpora": corpora, "totals": totals}


# -----------------------------------------------------------------------------
# Phase 2 - RAG query pipeline (run_query orchestrator)
# -----------------------------------------------------------------------------
def _validate_filters(filters: Optional[Dict[str, Any]]) -> tuple:
    """Validate optional F3 filters. Returns (ok, error, cleaned_filters)."""
    if filters is None:
        return True, None, None
    if not isinstance(filters, dict):
        return False, "filters must be an object", None

    cleaned: Dict[str, Any] = {}
    corpus = filters.get("corpus")
    if corpus is not None:
        if corpus not in VALID_CORPORA:
            return False, f"invalid corpus '{corpus}'; expected one of {VALID_CORPORA}", None
        cleaned["corpus"] = corpus

    file_type = filters.get("file_type")
    if file_type is not None:
        normalized = str(file_type).lower().lstrip(".")
        if normalized not in helper.SUPPORTED_FILE_TYPES:
            return False, f"invalid file_type '{file_type}'", None
        cleaned["file_type"] = normalized

    for date_key in ("date_from", "date_to"):
        value = filters.get(date_key)
        if value is not None:
            if not isinstance(value, str):
                return False, f"{date_key} must be an ISO date string", None
            cleaned[date_key] = value

    return True, None, (cleaned or None)


def _prepend_history(context: str, history: Optional[List[Dict[str, Any]]]) -> str:
    """Prepend the last few conversation turns to the context (sliding window)."""
    if not history or not isinstance(history, list):
        return context
    lines: List[str] = []
    for turn in history[-MAX_HISTORY_TURNS:]:
        if not isinstance(turn, dict):
            continue
        prev_q = (turn.get("question") or "").strip()
        prev_a = (turn.get("answer") or "").strip()
        if prev_q or prev_a:
            lines.append(f"User: {prev_q}\nAssistant: {prev_a}")
    if not lines:
        return context
    return "Previous conversation:\n" + "\n".join(lines) + "\n\nRelevant context:\n" + context


def _persist_query_safe(**fields: Any) -> Optional[str]:
    """Insert a queries row; on failure log and return None (never raises)."""
    try:
        return database.insert_query(**fields)
    except Exception as exc:  # noqa: BLE001 - persistence must not break the response
        log.error("Failed to persist query row: %s", exc)
        return None


def _build_query_response(
    *,
    query_id: Optional[str],
    question: str,
    rewritten_query: Optional[str],
    answer: Optional[str],
    refused: bool,
    citations: List[Dict[str, Any]],
    top_score: Optional[float],
    filters: Optional[Dict[str, Any]],
    cache_hit: bool,
    retrieval_ms: int,
    rerank_ms: int,
    generation_ms: int,
    total_ms: int,
    est_tokens: int,
    est_cost_usd: float,
    num_candidates: int,
) -> Dict[str, Any]:
    """Assemble the successful /query response payload."""
    return {
        "ok": True,
        "query_id": query_id,
        "question": question,
        "rewritten_query": rewritten_query,
        # On refusal the stored answer is NULL; the user still gets a safe message.
        "answer": REFUSAL_MESSAGE if refused else answer,
        "refused": refused,
        "citations": citations or [],
        "top_score": top_score,
        "filters": filters,
        "cache_hit": cache_hit,
        "timings": {
            "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms,
            "generation_ms": generation_ms,
            "total_ms": total_ms,
        },
        "est_tokens": est_tokens,
        "est_cost_usd": est_cost_usd,
        "num_candidates": num_candidates,
    }


def run_query(
    question: str,
    *,
    filters: Optional[Dict[str, Any]] = None,
    rewrite_enabled: bool = False,
    rewrite_method: str = "rewrite",
    alpha: float = helper.DEFAULT_ALPHA,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_RERANK_THRESHOLD,
    limit_per_side: int = DEFAULT_LIMIT_PER_SIDE,
    config_id: Optional[str] = None,
    use_cache: bool = True,
    history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the full RAG query pipeline (Phase 2) and return a response dict.

    Pipeline (control passes CONTROLLER -> DATABASE / HELPER at each step):
        validate -> F8 cache check -> F1 rewrite -> embed -> hybrid retrieve
        (F3 filters) -> fuse (alpha) -> cross-encoder re-rank -> F2 threshold
        refusal OR context assembly + Groq generation + F4 citations -> record
        F5 timings/cost -> persist queries row -> populate cache.

    Never raises: validation and pipeline failures are returned as structured
    dicts so the endpoint can map them to HTTP statuses.

    Args:
        question: The user question (required, non-empty, <= MAX_QUESTION_CHARS).
        filters: Optional F3 filters (corpus / file_type / date range).
        rewrite_enabled/rewrite_method: F1 query rewriting toggle + method.
        alpha: Semantic vs keyword fusion weight in [0, 1].
        top_k: Chunks kept after re-ranking.
        threshold: F2 refusal threshold on the best re-rank score.
        limit_per_side: Candidates per retrieval side.
        config_id: Active retrieval config (Phase 5); part of the cache key.
        use_cache: Whether to read/write the F8 response cache.
        history: Optional prior turns for sliding-window conversation memory.

    Returns:
        On success: ``{"ok": True, "query_id", "answer", "refused", "citations",
        "top_score", "cache_hit", "timings", ...}``. On failure:
        ``{"ok": False, "stage": "...", "error": "..."}``.
    """
    started = helper.now_perf()

    # --- 1. validation ----------------------------------------------------
    if not question or not str(question).strip():
        return {"ok": False, "stage": "validation", "error": "question is required"}
    question = str(question).strip()
    if len(question) > MAX_QUESTION_CHARS:
        return {"ok": False, "stage": "validation",
                "error": f"question too long (> {MAX_QUESTION_CHARS} chars)"}

    ok, filter_error, filters = _validate_filters(filters)
    if not ok:
        return {"ok": False, "stage": "validation", "error": filter_error}

    if not isinstance(top_k, int) or top_k <= 0:
        return {"ok": False, "stage": "validation", "error": "top_k must be a positive integer"}
    if rewrite_method not in helper.QUERY_REWRITE_METHODS:
        return {"ok": False, "stage": "validation",
                "error": f"invalid rewrite_method '{rewrite_method}'"}
    alpha = min(1.0, max(0.0, alpha))  # clamp rather than reject

    # --- 2. F8 cache check ------------------------------------------------
    cache = helper.get_response_cache()
    cache_key = helper.build_cache_key(question, filters, config_id)
    if use_cache:
        cached = cache.get(cache_key)
        if cached is not None:
            total_ms = helper.ms_since(started)
            query_id = _persist_query_safe(
                question=question,
                rewritten_query=cached.get("rewritten_query"),
                filters=filters,
                answer=cached.get("answer"),
                refused=cached.get("refused", False),
                citations=cached.get("citations"),
                top_score=cached.get("top_score"),
                total_ms=total_ms,
                cache_hit=True,
                config_id=config_id,
            )
            log.info("Cache HIT (%d ms)", total_ms)
            return _build_query_response(
                query_id=query_id, question=question,
                rewritten_query=cached.get("rewritten_query"),
                answer=cached.get("answer"), refused=cached.get("refused", False),
                citations=cached.get("citations") or [], top_score=cached.get("top_score"),
                filters=filters, cache_hit=True,
                retrieval_ms=0, rerank_ms=0, generation_ms=0, total_ms=total_ms,
                est_tokens=0, est_cost_usd=0.0, num_candidates=0,
            )

    # --- 3. F1 query rewriting / HyDE (safe fallback inside) --------------
    rewrite = helper.rewrite_query(question, method=rewrite_method, enabled=rewrite_enabled)
    search_text = rewrite["text"]            # what we embed (rewrite/HyDE or original)
    rewritten_query = rewrite["rewritten"]   # stored in queries.rewritten_query

    # --- 4. embed the (possibly rewritten) query -------------------------
    try:
        query_vector = helper.embed_text(search_text)
    except Exception as exc:
        log.error("Embedding failed: %s", exc)
        return {"ok": False, "stage": "embedding", "error": f"embedding failed: {exc}"}

    # --- 5. hybrid retrieval (semantic + keyword, F3 filters) ------------
    retrieval_start = helper.now_perf()
    try:
        # Keyword search uses the ORIGINAL question text; semantic uses the vector.
        candidates = database.hybrid_retrieval(
            query_vector, question, filters=filters, limit_per_side=limit_per_side
        )
    except Exception as exc:
        log.error("Retrieval failed: %s", exc)
        return {"ok": False, "stage": "retrieval", "error": f"retrieval failed: {exc}"}
    retrieval_ms = helper.ms_since(retrieval_start)

    # --- 6. fuse (alpha) then cross-encoder re-rank ----------------------
    fused = helper.fuse_candidates(candidates, alpha=alpha)
    rerank_start = helper.now_perf()
    try:
        reranked = helper.rerank(question, fused, top_k=top_k)
    except Exception as exc:
        log.error("Re-ranking failed: %s", exc)
        return {"ok": False, "stage": "rerank", "error": f"re-ranking failed: {exc}"}
    rerank_ms = helper.ms_since(rerank_start)
    top_score = reranked[0]["rerank_score"] if reranked else None

    # --- 7. F2 threshold refusal (skip generation) OR generate -----------
    if not reranked or top_score is None or top_score < threshold:
        refused = True
        answer = None
        citations: List[Dict[str, Any]] = []
        generation_ms = 0
        est_tokens = 0
        est_cost = 0.0
        log.info("Refusing query (top_score=%s < threshold=%s)", top_score, threshold)
    else:
        refused = False
        assembled = helper.assemble_context(reranked, max_chars=helper.DEFAULT_CONTEXT_MAX_CHARS)
        context_text = _prepend_history(assembled["context"], history)

        generation_start = helper.now_perf()
        try:
            generation = helper.generate_answer(question, context_text)
        except Exception as exc:
            log.error("Generation failed: %s", exc)
            return {
                "ok": False, "stage": "generation", "error": f"generation failed: {exc}",
                "retrieval_ms": retrieval_ms, "rerank_ms": rerank_ms,
            }
        generation_ms = helper.ms_since(generation_start)

        answer = generation["text"]
        est_tokens = generation.get("total_tokens") or 0
        est_cost = helper.estimate_cost(
            generation.get("model"),
            generation.get("prompt_tokens"),
            generation.get("completion_tokens"),
        )
        # F4: map the answer back to its source chunks.
        citations = helper.extract_citations(answer, assembled["used"])

    total_ms = helper.ms_since(started)

    # --- 8. persist the query row (F5) -----------------------------------
    query_id = _persist_query_safe(
        question=question,
        rewritten_query=rewritten_query,
        filters=filters,
        answer=answer,               # NULL in DB when refused
        refused=refused,
        citations=citations,
        top_score=top_score,
        retrieval_ms=retrieval_ms,
        rerank_ms=rerank_ms,
        generation_ms=generation_ms,
        total_ms=total_ms,
        est_tokens=est_tokens,
        est_cost_usd=est_cost,
        cache_hit=False,
        config_id=config_id,
    )

    # --- 9. populate the F8 cache ----------------------------------------
    if use_cache:
        cache.set(
            cache_key,
            {
                "rewritten_query": rewritten_query,
                "answer": answer,
                "refused": refused,
                "citations": citations,
                "top_score": top_score,
            },
        )

    return _build_query_response(
        query_id=query_id, question=question, rewritten_query=rewritten_query,
        answer=answer, refused=refused, citations=citations, top_score=top_score,
        filters=filters, cache_hit=False, retrieval_ms=retrieval_ms, rerank_ms=rerank_ms,
        generation_ms=generation_ms, total_ms=total_ms, est_tokens=est_tokens,
        est_cost_usd=est_cost, num_candidates=len(candidates),
    )


# -----------------------------------------------------------------------------
# Phase 2 - Feedback capture (F7)
# -----------------------------------------------------------------------------
def submit_feedback(
    query_id: str,
    rating: str,
    comment: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate and record a thumbs up/down rating for a query (F7).

    Validation happens here (controller layer) so the endpoint can map failures
    to the right HTTP status; the actual insert is delegated to
    :func:`database.insert_feedback`.

    Args:
        query_id: The query being rated (must be a valid, existing UUID).
        rating: ``'up'`` or ``'down'``.
        comment: Optional free-text comment (<= MAX_COMMENT_CHARS).

    Returns:
        - ``{"ok": True, "feedback_id": ...}`` on success.
        - ``{"ok": False, "invalid": True, "error": ...}`` for a bad id / rating
          / comment (maps to HTTP 400).
        - ``{"ok": False, "not_found": True, "error": ...}`` when the query does
          not exist (maps to HTTP 404).
        - ``{"ok": False, "error": ...}`` on an unexpected failure (HTTP 500).
    """
    # Edge case: malformed query_id -> reject before touching the database.
    try:
        uuid.UUID(str(query_id))
    except (ValueError, TypeError, AttributeError):
        return {"ok": False, "invalid": True, "error": f"invalid query_id: {query_id!r}"}

    # Edge case: rating must be exactly 'up' or 'down'.
    if rating not in ("up", "down"):
        return {"ok": False, "invalid": True, "error": "rating must be 'up' or 'down'"}

    # Edge case: comment type / length.
    if comment is not None:
        if not isinstance(comment, str):
            return {"ok": False, "invalid": True, "error": "comment must be a string"}
        if len(comment) > MAX_COMMENT_CHARS:
            return {
                "ok": False,
                "invalid": True,
                "error": f"comment too long (> {MAX_COMMENT_CHARS} chars)",
            }

    # Delegate the insert; a ValueError here means the query_id does not exist.
    try:
        feedback_id = database.insert_feedback(query_id, rating, comment)
    except ValueError as exc:
        return {"ok": False, "not_found": True, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - surface as a generic server error
        log.error("Failed to submit feedback for query %s: %s", query_id, exc)
        return {"ok": False, "error": f"could not submit feedback: {exc}"}

    return {"ok": True, "feedback_id": feedback_id}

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


def apply_migration(sql_path: str) -> Dict[str, Any]:
    """Apply a versioned SQL migration file and verify the resulting schema.

    Steps:
        1. ``read``   - validate the path exists, is a file, and is non-empty.
        2. ``apply``  - run the SQL atomically via :func:`database.run_migration`.
        3. ``verify`` - confirm the expected tables now exist with columns.

    Like :func:`verify_prerequisites`, this never raises to the caller; every
    failure is captured in the returned report.

    Args:
        sql_path: Path to the ``.sql`` migration file.

    Returns:
        A report dict: ``{"ok": bool, "checks": [{name, passed, message}, ...]}``.
    """
    checks: List[Dict[str, Any]] = []

    # --- Steps 1 & 2: read + apply the migration file --------------------
    if not _read_and_apply_sql(sql_path, checks):
        return _report(False, checks)

    # --- Step 3: verify the expected tables now exist ---------------------
    overall_ok = True
    try:
        with database.get_db_connection() as conn:
            for table, expected_cols in _EXPECTED_TABLES.items():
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

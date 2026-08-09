# =============================================================================
#  Self-Improving RAG Pipeline
#  Phase 1 - Foundation & Document Ingestion
#  File   : database.py
#  Layer  : DATABASE   (all database access functions)
# -----------------------------------------------------------------------------
#  Project layered flow:  main.py -> controller.py -> database.py -> helper.py
#
#  This module owns every interaction with the Supabase Postgres database.
#  It uses helper.load_settings() for credentials and helper.get_logger() for
#  logging (control passes DATABASE -> HELPER).
#
#  Connections are served from a threaded connection pool (created once at app
#  startup and closed at shutdown). Callers should borrow a connection via the
#  get_db_connection() context manager, which always returns it to the pool.
#
#  Contents:
#    * init_pool() / close_pool()   -> pool lifecycle (called from main.py)
#    * get_db_connection()          -> context-managed pooled connection
#    * check_select_one() / check_pgvector() -> Task 1 prerequisite checks
#    * run_migration() / get_table_columns() / get_indexes() -> schema helpers
#    * ingest_document()            -> full transactional ingestion pipeline
#      (delegates extract/chunk/embed to helper, then bulk-inserts chunks)
#    * similarity_search() / hybrid_retrieval() -> Phase 2 retrieval
#    * insert_query() / insert_feedback() / get_query() -> Phase 2 writes
# =============================================================================

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

import psycopg2
from psycopg2 import OperationalError
from psycopg2 import errors as pg_errors
from psycopg2 import pool as pg_pool
from psycopg2.extensions import connection as PgConnection
from psycopg2.extras import Json, execute_values

import helper
from helper import get_logger, load_settings

log = get_logger(__name__)

# Fail fast instead of hanging forever if the host is unreachable.
_CONNECT_TIMEOUT_SECONDS = 10

# Pool sizing. Kept small on purpose: the Supabase free tier has a modest
# connection limit, and this is a single-user MVP.
_POOL_MIN_CONN = 1
_POOL_MAX_CONN = 5

# Module-global pool. Created lazily / at startup, reused for the process life.
_CONNECTION_POOL: Optional[pg_pool.ThreadedConnectionPool] = None


def init_pool() -> None:
    """Create the global connection pool (idempotent).

    Safe to call multiple times: if the pool already exists this is a no-op.
    Credentials come from the validated :class:`~helper.Settings`. Individual
    connection parameters are used (not a DSN URL) so special characters in the
    password — e.g. ``#`` — need no URL-encoding. ``sslmode='require'`` is set
    because Supabase mandates TLS.

    Raises:
        psycopg2.OperationalError: If the initial connection(s) cannot be made.
    """
    global _CONNECTION_POOL
    if _CONNECTION_POOL is not None:
        log.debug("Connection pool already initialised; skipping")
        return

    settings = load_settings()
    try:
        _CONNECTION_POOL = pg_pool.ThreadedConnectionPool(
            minconn=_POOL_MIN_CONN,
            maxconn=_POOL_MAX_CONN,
            host=settings.db_host,
            port=settings.db_port,
            dbname=settings.db_name,
            user=settings.db_user,
            password=settings.db_password,
            sslmode="require",
            connect_timeout=_CONNECT_TIMEOUT_SECONDS,
        )
        log.info(
            "DB connection pool initialised (min=%d, max=%d) for %s",
            _POOL_MIN_CONN,
            _POOL_MAX_CONN,
            settings.safe_summary(),
        )
    except OperationalError as exc:
        # Do not leak the password; log only the driver's message.
        log.error("Could not initialise connection pool (%s): %s", settings.safe_summary(), exc)
        raise


def close_pool() -> None:
    """Close every connection in the pool and discard it (idempotent)."""
    global _CONNECTION_POOL
    if _CONNECTION_POOL is not None:
        try:
            _CONNECTION_POOL.closeall()
            log.info("DB connection pool closed")
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            log.warning("Error while closing connection pool: %s", exc)
        finally:
            _CONNECTION_POOL = None


@contextmanager
def get_db_connection() -> Iterator[PgConnection]:
    """Borrow a connection from the pool and guarantee it is returned.

    Usage::

        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(...)

    If the pool has not been initialised yet, it is created lazily. On a clean
    exit the connection is returned to the pool for reuse; if the ``with`` body
    raises, the connection is discarded (``close=True``) so a possibly-broken
    connection is never handed back out.

    Yields:
        A pooled psycopg2 connection.

    Raises:
        psycopg2.OperationalError: If the pool cannot be initialised.
        psycopg2.pool.PoolError: If no connection is available.
    """
    # Lazy init so scripts/tests that forget to call init_pool() still work.
    if _CONNECTION_POOL is None:
        init_pool()

    assert _CONNECTION_POOL is not None  # for type-checkers; init_pool guarantees it
    conn = _CONNECTION_POOL.getconn()
    try:
        yield conn
    except Exception:
        # Discard a potentially broken connection instead of reusing it.
        _CONNECTION_POOL.putconn(conn, close=True)
        raise
    else:
        _CONNECTION_POOL.putconn(conn)


def check_select_one(conn: PgConnection) -> bool:
    """Run ``SELECT 1`` to confirm the connection can execute queries.

    Args:
        conn: An open psycopg2 connection.

    Returns:
        ``True`` if the query returns the value ``1``; ``False`` otherwise.

    Raises:
        psycopg2.Error: If the query itself fails at the driver level.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT 1;")
        row = cur.fetchone()
        # Edge case: an unexpected/empty result is treated as a failed check.
        result = row is not None and row[0] == 1
        log.debug("SELECT 1 returned: %r", row)
        return result


def check_pgvector(conn: PgConnection) -> bool:
    """Check whether the ``pgvector`` extension is enabled on the database.

    Mirrors the Phase 0 verification query
    ``select * from pg_extension where extname = 'vector';``.

    Args:
        conn: An open psycopg2 connection.

    Returns:
        ``True`` if the ``vector`` extension is installed; ``False`` otherwise.

    Raises:
        psycopg2.Error: If the query itself fails at the driver level.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector';")
        enabled = cur.fetchone() is not None
        log.debug("pgvector extension enabled: %s", enabled)
        return enabled


def run_migration(sql_text: str, label: str = "migration") -> None:
    """Execute a SQL migration script inside a single transaction.

    The entire script is run atomically: if any statement fails, the whole
    transaction is rolled back so the schema is never left half-applied.

    Args:
        sql_text: The full SQL script to execute (may contain many statements).
        label:    A short name used in log messages (e.g. the migration file).

    Raises:
        ValueError: If ``sql_text`` is empty or whitespace-only.
        psycopg2.Error: If executing the SQL fails (after rolling back).
    """
    # Edge case: refuse to run an empty script.
    if not sql_text or not sql_text.strip():
        raise ValueError(f"Migration '{label}' is empty - nothing to run")

    with get_db_connection() as conn:
        try:
            with conn.cursor() as cur:
                cur.execute(sql_text)
            conn.commit()
            log.info("Migration '%s' applied successfully", label)
        except Exception as exc:
            # Roll back so a partial failure leaves the DB untouched.
            conn.rollback()
            log.error("Migration '%s' failed and was rolled back: %s", label, exc)
            raise


def get_table_columns(conn: PgConnection, table_name: str) -> list[tuple[str, str]]:
    """Return the columns of a table in the ``public`` schema.

    Used to verify that a migration created the expected structure.

    Args:
        conn: An open psycopg2 connection.
        table_name: The table to inspect.

    Returns:
        A list of ``(column_name, data_type)`` tuples, ordered by position.
        An empty list means the table does not exist.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s
            ORDER BY ordinal_position;
            """,
            (table_name,),
        )
        columns = [(row[0], row[1]) for row in cur.fetchall()]
        log.debug("Table '%s' has %d column(s)", table_name, len(columns))
        return columns


def get_indexes(conn: PgConnection, table_name: str) -> list[str]:
    """Return the names of all indexes defined on a table in ``public``.

    Used to verify that an index migration created the expected indexes.

    Args:
        conn: An open psycopg2 connection.
        table_name: The table to inspect.

    Returns:
        A list of index names (empty if the table has none / does not exist).
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT indexname
            FROM pg_indexes
            WHERE schemaname = 'public' AND tablename = %s
            ORDER BY indexname;
            """,
            (table_name,),
        )
        indexes = [row[0] for row in cur.fetchall()]
        log.debug("Table '%s' has %d index(es): %s", table_name, len(indexes), indexes)
        return indexes


# -----------------------------------------------------------------------------
# Ingestion pipeline (documents + chunks)
# -----------------------------------------------------------------------------
def _vector_literal(vector: List[float]) -> str:
    """Format an embedding as a pgvector text literal, e.g. ``[0.1,0.2,...]``.

    Inserted with an explicit ``::vector`` cast, so no extra driver adapters are
    required for the ``vector(384)`` column.
    """
    return "[" + ",".join(f"{float(x):.8f}" for x in vector) + "]"


def _delete_existing_document(conn: PgConnection, filename: str, corpus: str) -> int:
    """Delete any prior document(s) with the same filename + corpus.

    Used for re-ingestion: the ON DELETE CASCADE foreign key removes the old
    chunks automatically. Returns the number of document rows deleted.
    """
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM documents WHERE filename = %s AND corpus = %s;",
            (filename, corpus),
        )
        return cur.rowcount


def _insert_document_pending(
    conn: PgConnection,
    *,
    filename: str,
    corpus: str,
    file_type: str,
    file_size_bytes: int,
    chunk_strategy: str,
    chunk_size: int,
    chunk_overlap: int,
    embed_model: str,
) -> str:
    """Insert a new ``documents`` row with status ``pending`` and return doc_id."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (
                filename, corpus, file_type, file_size_bytes,
                chunk_strategy, chunk_size, chunk_overlap, embed_model, status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'pending')
            RETURNING doc_id;
            """,
            (
                filename,
                corpus,
                file_type,
                file_size_bytes,
                chunk_strategy,
                chunk_size,
                chunk_overlap,
                embed_model,
            ),
        )
        return cur.fetchone()[0]


def _bulk_insert_chunks(
    conn: PgConnection,
    doc_id: str,
    chunks: List["helper.Chunk"],
    embeddings: List[List[float]],
    corpus: str,
    filename: str,
) -> None:
    """Bulk-insert all chunk rows for a document in one round-trip.

    ``corpus`` and ``filename`` are denormalised onto each chunk (F3 groundwork).
    The embedding is passed as a text literal cast to ``vector`` via the template.
    """
    rows = [
        (
            str(doc_id),
            chunk.chunk_index,
            chunk.text,
            chunk.char_count,
            chunk.page_number,   # None -> SQL NULL for non-PDF chunks
            corpus,
            filename,
            _vector_literal(embedding),
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]
    with conn.cursor() as cur:
        execute_values(
            cur,
            """
            INSERT INTO chunks (
                doc_id, chunk_index, content, char_count,
                page_number, corpus, filename, embedding
            )
            VALUES %s
            """,
            rows,
            template="(%s, %s, %s, %s, %s, %s, %s, %s::vector)",
        )


def _update_document_indexed(conn: PgConnection, doc_id: str, chunk_count: int) -> None:
    """Mark a document as successfully indexed and record its chunk count."""
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE documents SET status = 'indexed', chunk_count = %s, "
            "error_message = NULL WHERE doc_id = %s;",
            (chunk_count, str(doc_id)),
        )


def _update_document_failed(conn: PgConnection, doc_id: str, error_message: str) -> None:
    """Mark a document as failed and store a (truncated) error message."""
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE documents SET status = 'failed', error_message = %s "
            "WHERE doc_id = %s;",
            (error_message[:2000], str(doc_id)),
        )


def ingest_document(
    *,
    data: bytes,
    filename: str,
    corpus: str,
    file_type: str,
    chunk_strategy: str = helper.DEFAULT_CHUNK_STRATEGY,
    chunk_size: int = helper.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = helper.DEFAULT_CHUNK_OVERLAP,
    replace_existing: bool = True,
) -> Dict[str, Any]:
    """Run the full ingestion pipeline for a single document.

    Flow (control passes DATABASE -> HELPER for the processing steps):
        1. Optional re-ingestion cleanup: delete any prior doc with the same
           (filename, corpus); cascade removes its chunks.
        2. Insert a ``documents`` row as ``pending`` (committed immediately, so
           a record exists even if later steps fail).
        3. Extract -> chunk -> embed (helper functions).
        4. Bulk-insert chunks, then mark the document ``indexed`` (one commit).
        5. On ANY processing failure: roll back the chunk inserts and mark the
           document ``failed`` with the error message.

    Args:
        data: Raw file bytes.
        filename: Sanitised filename (validation happens in the controller).
        corpus: One of banking/medical/technical.
        file_type: One of pdf/docx/txt/csv.
        chunk_strategy/chunk_size/chunk_overlap: Chunking configuration.
        replace_existing: If True, replace a prior same-name upload.

    Returns:
        A result dict, e.g. ``{"doc_id": ..., "status": "indexed",
        "chunk_count": N, "replaced": M}`` or ``{..., "status": "failed",
        "error": "..."}``.

    Raises:
        Exception: Only for infrastructure failures (connection / cleanup /
            pending-insert). Processing failures are captured as status=failed.
    """
    file_size_bytes = len(data) if data else 0
    result: Dict[str, Any] = {"filename": filename, "corpus": corpus}

    with get_db_connection() as conn:
        # --- 1. re-ingestion cleanup -------------------------------------
        replaced = 0
        if replace_existing:
            try:
                replaced = _delete_existing_document(conn, filename, corpus)
                conn.commit()
                if replaced:
                    log.info("Replaced %d existing '%s' document(s) in %s", replaced, filename, corpus)
            except Exception as exc:
                conn.rollback()
                log.error("Re-ingestion cleanup failed for '%s': %s", filename, exc)
                raise
        result["replaced"] = replaced

        # --- 2. insert pending document row ------------------------------
        doc_id = _insert_document_pending(
            conn,
            filename=filename,
            corpus=corpus,
            file_type=file_type,
            file_size_bytes=file_size_bytes,
            chunk_strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embed_model=helper.EMBED_MODEL_NAME,
        )
        conn.commit()
        result["doc_id"] = str(doc_id)

        # --- 3-4. process + bulk insert (atomic) -------------------------
        try:
            segments = helper.extract_text(data, file_type, filename)
            chunks = helper.chunk_segments(segments, chunk_strategy, chunk_size, chunk_overlap)
            embeddings = helper.embed_chunks(chunks)

            # Defensive: chunk/embedding counts must line up.
            if len(embeddings) != len(chunks):
                raise RuntimeError(
                    f"embedding count {len(embeddings)} != chunk count {len(chunks)}"
                )

            _bulk_insert_chunks(conn, doc_id, chunks, embeddings, corpus, filename)
            _update_document_indexed(conn, doc_id, len(chunks))
            conn.commit()

            result.update(status="indexed", chunk_count=len(chunks))
            log.info("Ingested '%s' -> %d chunk(s) (doc_id=%s)", filename, len(chunks), doc_id)

        except Exception as exc:
            # --- 5. failure path: undo partial chunks, mark failed -------
            conn.rollback()
            try:
                _update_document_failed(conn, doc_id, str(exc))
                conn.commit()
            except Exception as inner:  # pragma: no cover - best effort
                conn.rollback()
                log.error("Also failed to mark '%s' as failed: %s", filename, inner)
            result.update(status="failed", chunk_count=0, error=str(exc))
            log.error("Ingestion FAILED for '%s' (doc_id=%s): %s", filename, doc_id, exc)

    return result


# -----------------------------------------------------------------------------
# Document reads (for the API)
# -----------------------------------------------------------------------------
# Column order used when returning document rows as JSON-safe dicts.
_DOCUMENT_COLUMNS = (
    "doc_id",
    "filename",
    "corpus",
    "file_type",
    "file_size_bytes",
    "chunk_count",
    "chunk_strategy",
    "chunk_size",
    "chunk_overlap",
    "embed_model",
    "status",
    "error_message",
    "created_at",
)


def _row_to_document(row: tuple) -> Dict[str, Any]:
    """Convert a documents row tuple into a JSON-serialisable dict."""
    document = dict(zip(_DOCUMENT_COLUMNS, row))
    # UUID and datetime are not JSON-native -> normalise them.
    document["doc_id"] = str(document["doc_id"])
    if document["created_at"] is not None:
        document["created_at"] = document["created_at"].isoformat()
    return document


def list_documents() -> List[Dict[str, Any]]:
    """Return all documents, newest first, as JSON-safe dicts."""
    columns = ", ".join(_DOCUMENT_COLUMNS)
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT {columns} FROM documents ORDER BY created_at DESC;")
            rows = cur.fetchall()
    log.debug("Listed %d document(s)", len(rows))
    return [_row_to_document(row) for row in rows]


def get_document(doc_id: str) -> Optional[Dict[str, Any]]:
    """Return a single document by id, or ``None`` if it does not exist."""
    columns = ", ".join(_DOCUMENT_COLUMNS)
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT {columns} FROM documents WHERE doc_id = %s;", (str(doc_id),)
            )
            row = cur.fetchone()
    return _row_to_document(row) if row else None


# -----------------------------------------------------------------------------
# Semantic similarity search (pgvector cosine)
# -----------------------------------------------------------------------------
def similarity_search(
    query_embedding: List[float],
    top_k: int = 5,
    corpus: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return the ``top_k`` chunks most similar to a query embedding.

    Uses pgvector cosine distance (``embedding <=> query``); the HNSW index
    (migration 003) accelerates this. Optionally restricts the search to a
    single corpus (F3 groundwork).

    Args:
        query_embedding: A 384-dim query vector (from :func:`helper.embed_text`).
        top_k: Maximum number of chunks to return (must be > 0).
        corpus: Optional corpus filter (banking/medical/technical).

    Returns:
        A list of result dicts (highest similarity first), each with
        ``chunk_id``, ``doc_id``, ``content``, ``filename``, ``page_number``,
        ``corpus`` and a ``similarity`` score in ``[0, 1]``.

    Raises:
        ValueError: If ``query_embedding`` is empty or ``top_k`` <= 0.
        psycopg2.Error: On a database failure.
    """
    if not query_embedding:
        raise ValueError("query_embedding must not be empty")
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    vector = _vector_literal(query_embedding)
    params: Dict[str, Any] = {"vec": vector, "k": top_k}
    where_clause = ""
    if corpus:
        where_clause = "WHERE corpus = %(corpus)s"
        params["corpus"] = corpus

    # cosine similarity = 1 - cosine distance; order by distance ascending.
    sql = f"""
        SELECT chunk_id, doc_id, content, filename, page_number, corpus,
               1 - (embedding <=> %(vec)s::vector) AS similarity
        FROM chunks
        {where_clause}
        ORDER BY embedding <=> %(vec)s::vector
        LIMIT %(k)s;
    """

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    results = [
        {
            "chunk_id": str(row[0]),
            "doc_id": str(row[1]),
            "content": row[2],
            "filename": row[3],
            "page_number": row[4],
            "corpus": row[5],
            "similarity": float(row[6]),
        }
        for row in rows
    ]
    log.debug(
        "similarity_search returned %d result(s) (top_k=%d, corpus=%s)",
        len(results),
        top_k,
        corpus,
    )
    return results


def get_ingestion_stats() -> Dict[str, Any]:
    """Return document/chunk counts and database size for Phase 1 verification.

    Returns:
        A dict with document counts by status, total chunk count, and the
        database size (bytes + MB) for the Supabase free-tier 500 MB check.
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    count(*)                                        AS total,
                    count(*) FILTER (WHERE status = 'indexed')      AS indexed,
                    count(*) FILTER (WHERE status = 'failed')       AS failed,
                    count(*) FILTER (WHERE status = 'pending')      AS pending
                FROM documents;
                """
            )
            d_total, d_indexed, d_failed, d_pending = cur.fetchone()

            cur.execute("SELECT count(*) FROM chunks;")
            c_total = cur.fetchone()[0]

            cur.execute("SELECT pg_database_size(current_database());")
            db_size = cur.fetchone()[0]

    return {
        "documents_total": d_total,
        "documents_indexed": d_indexed,
        "documents_failed": d_failed,
        "documents_pending": d_pending,
        "chunks_total": c_total,
        "db_size_bytes": db_size,
        "db_size_mb": round(db_size / 1024 / 1024, 2),
    }


# -----------------------------------------------------------------------------
# Hybrid retrieval (pgvector semantic + Postgres full-text keyword) - Phase 2
# -----------------------------------------------------------------------------
# Allowed F3 filter fields, mapped to their SQL condition. Only these keys are
# ever turned into SQL (a whitelist) - values are always passed as bound
# parameters, so this is safe from injection.
_RETRIEVAL_FILTERS = {
    "corpus": "c.corpus = %(corpus)s",
    "file_type": "d.file_type = %(file_type)s",
    "date_from": "d.created_at >= %(date_from)s",
    "date_to": "d.created_at <= %(date_to)s",
}


def _build_retrieval_filters(filters: Optional[Dict[str, Any]]) -> tuple:
    """Build the optional F3 filter SQL fragment + bound params.

    Args:
        filters: Optional dict with any of ``corpus``, ``file_type``,
            ``date_from``, ``date_to`` (unknown keys are ignored; None/empty
            values are skipped).

    Returns:
        ``(clause, params)`` where ``clause`` is either "" or begins with
        " AND ..." so it can be appended to a WHERE clause.
    """
    conditions: List[str] = []
    params: Dict[str, Any] = {}
    if filters:
        for field, condition in _RETRIEVAL_FILTERS.items():
            value = filters.get(field)
            if value:  # skip None / empty values -> NULL means "no filter"
                conditions.append(condition)
                params[field] = value
    clause = (" AND " + " AND ".join(conditions)) if conditions else ""
    return clause, params


def hybrid_retrieval(
    query_embedding: List[float],
    query_text: str,
    *,
    filters: Optional[Dict[str, Any]] = None,
    limit_per_side: int = 30,
) -> List[Dict[str, Any]]:
    """Retrieve candidate chunks by BOTH semantic and keyword search (F3-aware).

    Runs two CTEs in one round-trip:
      * ``semantic`` - pgvector cosine nearest neighbours (top ``limit_per_side``)
      * ``keyword``  - Postgres full-text ``ts_rank`` matches (top ``limit_per_side``)
    then FULL OUTER JOINs them on ``chunk_id`` so each returned candidate carries
    a ``sem_score`` and/or ``kw_score`` (whichever side found it). The application
    layer (helper.fuse_candidates) then fuses + re-ranks these.

    Args:
        query_embedding: 384-dim query vector (from helper.embed_text).
        query_text: Raw query text for keyword search (empty -> semantic only).
        filters: Optional F3 filters (corpus / file_type / date range).
        limit_per_side: Max candidates per search side (default 30).

    Returns:
        A list of candidate dicts with ``chunk_id``, ``doc_id``, ``content``,
        ``filename``, ``page_number``, ``corpus``, ``sem_score``, ``kw_score``.
        Empty list if nothing matches.

    Raises:
        ValueError: If ``query_embedding`` is empty or ``limit_per_side`` <= 0.
        psycopg2.Error: On a database failure (e.g. a bad date filter value).
    """
    if not query_embedding:
        raise ValueError("hybrid_retrieval requires a non-empty query_embedding")
    if limit_per_side <= 0:
        raise ValueError(f"limit_per_side must be positive, got {limit_per_side}")

    filter_clause, filter_params = _build_retrieval_filters(filters)
    params: Dict[str, Any] = {
        "qvec": _vector_literal(query_embedding),
        "qtext": query_text or "",
        "limit_per_side": limit_per_side,
    }
    params.update(filter_params)

    # The whitelisted filter_clause contains only static condition strings; all
    # user values are bound parameters, so the f-string is injection-safe.
    sql = f"""
        WITH semantic AS (
            SELECT c.chunk_id, c.doc_id, c.content, c.filename, c.page_number, c.corpus,
                   1 - (c.embedding <=> %(qvec)s::vector) AS sem_score
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE TRUE{filter_clause}
            ORDER BY c.embedding <=> %(qvec)s::vector
            LIMIT %(limit_per_side)s
        ),
        keyword AS (
            SELECT c.chunk_id, c.doc_id, c.content, c.filename, c.page_number, c.corpus,
                   ts_rank(c.fts, plainto_tsquery('english', %(qtext)s)) AS kw_score
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.fts @@ plainto_tsquery('english', %(qtext)s){filter_clause}
            ORDER BY kw_score DESC
            LIMIT %(limit_per_side)s
        )
        SELECT
            COALESCE(s.chunk_id, k.chunk_id)         AS chunk_id,
            COALESCE(s.doc_id, k.doc_id)             AS doc_id,
            COALESCE(s.content, k.content)           AS content,
            COALESCE(s.filename, k.filename)         AS filename,
            COALESCE(s.page_number, k.page_number)   AS page_number,
            COALESCE(s.corpus, k.corpus)             AS corpus,
            s.sem_score,
            k.kw_score
        FROM semantic s
        FULL OUTER JOIN keyword k ON s.chunk_id = k.chunk_id
        ORDER BY COALESCE(s.sem_score, 0) DESC, COALESCE(k.kw_score, 0) DESC;
    """

    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
    except Exception as exc:
        log.error("hybrid_retrieval query failed: %s", exc)
        raise

    results = [
        {
            "chunk_id": str(row[0]),
            "doc_id": str(row[1]),
            "content": row[2],
            "filename": row[3],
            "page_number": row[4],
            "corpus": row[5],
            "sem_score": float(row[6]) if row[6] is not None else None,
            "kw_score": float(row[7]) if row[7] is not None else None,
        }
        for row in rows
    ]
    log.debug(
        "hybrid_retrieval: %d candidate(s) (limit_per_side=%d, filters=%s)",
        len(results),
        limit_per_side,
        filters,
    )
    return results


# -----------------------------------------------------------------------------
# Query & feedback persistence (Phase 2)
# -----------------------------------------------------------------------------
# Column order for reading a queries row back as a JSON-safe dict.
_QUERY_COLUMNS = (
    "query_id",
    "question",
    "rewritten_query",
    "filters",
    "answer",
    "refused",
    "citations",
    "top_score",
    "retrieval_ms",
    "rerank_ms",
    "generation_ms",
    "total_ms",
    "est_tokens",
    "est_cost_usd",
    "cache_hit",
    "config_id",
    "created_at",
)


def _row_to_query(row: tuple) -> Dict[str, Any]:
    """Convert a queries row tuple into a JSON-serialisable dict.

    psycopg2 already decodes the jsonb ``filters``/``citations`` columns into
    Python objects; here we normalise the UUID, timestamp, and numeric types.
    """
    query = dict(zip(_QUERY_COLUMNS, row))
    query["query_id"] = str(query["query_id"])
    if query.get("config_id") is not None:
        query["config_id"] = str(query["config_id"])
    if query.get("created_at") is not None:
        query["created_at"] = query["created_at"].isoformat()
    if query.get("est_cost_usd") is not None:
        query["est_cost_usd"] = float(query["est_cost_usd"])
    if query.get("top_score") is not None:
        query["top_score"] = float(query["top_score"])
    return query


def insert_query(
    *,
    question: str,
    rewritten_query: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    answer: Optional[str] = None,
    refused: bool = False,
    citations: Optional[List[Dict[str, Any]]] = None,
    top_score: Optional[float] = None,
    retrieval_ms: Optional[int] = None,
    rerank_ms: Optional[int] = None,
    generation_ms: Optional[int] = None,
    total_ms: Optional[int] = None,
    est_tokens: Optional[int] = None,
    est_cost_usd: Optional[float] = None,
    cache_hit: bool = False,
    config_id: Optional[str] = None,
) -> str:
    """Insert one row into ``queries`` and return its ``query_id``.

    Records everything the RAG pipeline produced: F1 rewrite, F3 filters, the
    answer (NULL when the F2 refusal fired), F4 citations, F5 timings/cost, and
    the F8 cache flag. ``filters`` and ``citations`` are stored as jsonb.

    Args:
        question: The raw user question (required, non-empty).
        (all other args): The corresponding queries columns; None -> SQL NULL.

    Returns:
        The new ``query_id`` as a string.

    Raises:
        ValueError: If ``question`` is empty/whitespace.
        psycopg2.Error: On a database failure (transaction rolled back).
    """
    if not question or not str(question).strip():
        raise ValueError("insert_query requires a non-empty question")

    with get_db_connection() as conn:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO queries (
                        question, rewritten_query, filters, answer, refused,
                        citations, top_score, retrieval_ms, rerank_ms,
                        generation_ms, total_ms, est_tokens, est_cost_usd,
                        cache_hit, config_id
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING query_id;
                    """,
                    (
                        question,
                        rewritten_query,
                        # None -> SQL NULL; a dict/list -> jsonb via Json adapter.
                        Json(filters) if filters is not None else None,
                        answer,
                        refused,
                        Json(citations) if citations is not None else None,
                        top_score,
                        retrieval_ms,
                        rerank_ms,
                        generation_ms,
                        total_ms,
                        est_tokens,
                        est_cost_usd,
                        cache_hit,
                        str(config_id) if config_id else None,
                    ),
                )
                query_id = cur.fetchone()[0]
            conn.commit()
            log.info(
                "Inserted query %s (refused=%s, cache_hit=%s)", query_id, refused, cache_hit
            )
            return str(query_id)
        except Exception as exc:
            conn.rollback()
            log.error("Failed to insert query: %s", exc)
            raise


def insert_feedback(query_id: str, rating: str, comment: Optional[str] = None) -> str:
    """Insert one thumbs up/down feedback row (F7) and return its id.

    Args:
        query_id: The query being rated (must exist).
        rating: ``'up'`` or ``'down'``.
        comment: Optional free-text comment.

    Returns:
        The new ``feedback_id`` as a string.

    Raises:
        ValueError: If ``rating`` is invalid, or ``query_id`` is malformed /
            does not reference an existing query.
        psycopg2.Error: On any other database failure.
    """
    if rating not in ("up", "down"):
        raise ValueError(f"rating must be 'up' or 'down', got {rating!r}")

    with get_db_connection() as conn:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO feedback (query_id, rating, comment)
                    VALUES (%s, %s, %s)
                    RETURNING feedback_id;
                    """,
                    (str(query_id), rating, comment),
                )
                feedback_id = cur.fetchone()[0]
            conn.commit()
            log.info("Inserted feedback %s for query %s (%s)", feedback_id, query_id, rating)
            return str(feedback_id)
        except (pg_errors.ForeignKeyViolation, pg_errors.InvalidTextRepresentation) as exc:
            # Edge cases: query_id does not exist, or is not a valid UUID.
            conn.rollback()
            raise ValueError(f"query_id {query_id!r} is invalid or does not exist") from exc
        except Exception as exc:
            conn.rollback()
            log.error("Failed to insert feedback: %s", exc)
            raise


def get_query(query_id: str) -> Optional[Dict[str, Any]]:
    """Return a single query row by id (JSON-safe dict), or ``None``."""
    columns = ", ".join(_QUERY_COLUMNS)
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT {columns} FROM queries WHERE query_id = %s;", (str(query_id),))
            row = cur.fetchone()
    return _row_to_query(row) if row else None


def list_queries(limit: int = 50) -> List[Dict[str, Any]]:
    """Return recent query rows (newest first) as JSON-safe dicts."""
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    columns = ", ".join(_QUERY_COLUMNS)
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT {columns} FROM queries ORDER BY created_at DESC LIMIT %s;",
                (limit,),
            )
            rows = cur.fetchall()
    return [_row_to_query(row) for row in rows]

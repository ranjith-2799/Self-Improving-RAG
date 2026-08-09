# =============================================================================
#  Self-Improving RAG Pipeline
#  Phase 1 - Foundation & Document Ingestion
#  File   : helper.py
#  Layer  : HELPER   (utility functions)
# -----------------------------------------------------------------------------
#  Project layered flow:  main.py -> controller.py -> database.py -> helper.py
#
#  This module holds the cross-cutting helper utilities that every other layer
#  depends on:
#    * get_logger()          -> a professional, reusable, duplicate-safe logger
#    * load_settings()       -> loads & validates configuration from the .env
#    * get_embedding_model() -> loads the Sentence-Transformers model ONCE
#    * embed_texts()/embed_text() -> produce 384-dim embedding vectors
#    * get_cross_encoder()/rerank() -> Phase 2 cross-encoder re-ranking
#    * get_groq_client()/groq_generate()/generate_answer() -> Groq LLM calls
#    * rewrite_query() -> F1 query rewriting / HyDE (toggleable)
#    * fuse_candidates()/assemble_context() -> hybrid fusion + context assembly
#    * extract_citations() -> F4 answer->chunk citation spans
#    * estimate_tokens()/estimate_cost()/ms_since() -> F5 cost & latency
#    * build_cache_key()/get_response_cache() -> F8 cache key + LRU cache
#    * extract_text()/extract_document() -> per-file-type text extraction
#    * normalize_whitespace() -> clean extracted text
#    * chunk_segments()/chunk_text() -> split text into overlapping chunks
#
#  The embedding model is a process-wide singleton (loaded lazily and cached),
#  so the ~90 MB model is read from disk only once. Heavy parsing libraries
#  (fitz/PyMuPDF, python-docx, pandas) are imported lazily inside their
#  extractors so importing this module stays cheap.
# =============================================================================

from __future__ import annotations

import copy
import hashlib
import io
import json
import logging
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from dotenv import find_dotenv, load_dotenv
from tenacity import (
    Retrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

if TYPE_CHECKING:  # import only for type hints; avoids importing torch at runtime
    from sentence_transformers import CrossEncoder, SentenceTransformer

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str) -> logging.Logger:
    """Return a configured :class:`logging.Logger`.

    The logger writes to stdout with a consistent, readable format. The log
    level is taken from the ``LOG_LEVEL`` environment variable (default
    ``INFO``). Handlers are attached only once, so repeated imports of a module
    never produce duplicate log lines.

    Args:
        name: Logger name, conventionally the module ``__name__``.

    Returns:
        A ready-to-use logger instance.
    """
    logger = logging.getLogger(name)

    # Edge case: avoid attaching a second handler if this logger was already
    # configured (happens on module re-import or repeated calls).
    if logger.handlers:
        return logger

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))
    logger.addHandler(handler)

    # Prevent messages from also bubbling up to the (unconfigured) root logger.
    logger.propagate = False
    return logger


# Module-level logger for this file.
log = get_logger(__name__)


# -----------------------------------------------------------------------------
# Configuration / Settings
# -----------------------------------------------------------------------------
# Only these variables are strictly required for Phase 1 (a direct Postgres
# connection). The Supabase API keys and Groq key are optional at this stage.
REQUIRED_DB_VARS = ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or malformed."""


@dataclass(frozen=True)
class Settings:
    """Immutable, validated application settings loaded from the environment.

    Attributes:
        db_host:      Postgres host (Supabase direct connection).
        db_port:      Postgres port (integer).
        db_name:      Database name.
        db_user:      Database user.
        db_password:  Database password (raw; do NOT URL-encode for psycopg2).
        supabase_url: Optional Supabase project URL.
        groq_api_key: Optional Groq API key (used from Phase 2 onward).
    """

    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str
    supabase_url: Optional[str] = None
    groq_api_key: Optional[str] = None

    def safe_summary(self) -> str:
        """Return a human-readable connection summary with NO secrets."""
        return f"{self.db_user}@{self.db_host}:{self.db_port}/{self.db_name}"


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    """Load and validate configuration from the ``.env`` file.

    The ``.env`` file is located by walking up the directory tree from the
    current working directory, so the loader works whether the backend is run
    from the ``backend/`` folder or the project root.

    The result is cached (``lru_cache``) so the file is parsed only once per
    process.

    Returns:
        A validated :class:`Settings` instance.

    Raises:
        ConfigError: If required variables are missing, or ``DB_PORT`` is not a
            valid integer.
    """
    # Edge case: .env may be absent (e.g. in CI where vars are injected). In
    # that case we fall back to the real process environment and only warn.
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path)
        log.debug("Loaded environment from %s", dotenv_path)
    else:
        log.warning(".env file not found; relying on process environment variables")

    # Edge case: one or more required variables missing/empty.
    missing = [var for var in REQUIRED_DB_VARS if not os.getenv(var)]
    if missing:
        raise ConfigError(
            "Missing required environment variable(s): " + ", ".join(missing)
        )

    # Edge case: DB_PORT present but not an integer.
    port_raw = os.getenv("DB_PORT")
    try:
        db_port = int(port_raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"DB_PORT must be an integer, got: {port_raw!r}") from exc

    settings = Settings(
        db_host=os.getenv("DB_HOST", ""),
        db_port=db_port,
        db_name=os.getenv("DB_NAME", ""),
        db_user=os.getenv("DB_USER", ""),
        db_password=os.getenv("DB_PASSWORD", ""),
        # getenv returns "" for the blank keys in .env; normalise to None.
        supabase_url=os.getenv("SUPABASE_URL") or None,
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
    )
    log.debug("Settings loaded for %s", settings.safe_summary())
    return settings


# -----------------------------------------------------------------------------
# Embeddings (Sentence-Transformers, all-MiniLM-L6-v2)
# -----------------------------------------------------------------------------
# The embedding model name and its output dimensionality. The dimension MUST
# match the vector(384) column in the chunks table; a mismatch would make every
# insert fail, so we assert it explicitly when the model loads.
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384

# Batch size used when encoding many chunks at once (memory vs. speed trade-off).
_EMBED_BATCH_SIZE = 32


class EmbeddingError(RuntimeError):
    """Raised when the embedding model fails to load or produces bad output."""


@lru_cache(maxsize=1)
def get_embedding_model() -> "SentenceTransformer":
    """Load and return the embedding model as a process-wide singleton.

    The heavy ``sentence_transformers`` import is done inside the function so
    that merely importing :mod:`helper` (e.g. for the logger or settings) does
    not pull in PyTorch. ``lru_cache`` guarantees the model is loaded only once.

    On first ever run the model (~90 MB) is downloaded and cached locally by the
    ``sentence_transformers`` library; subsequent loads are read from disk.

    Returns:
        The loaded :class:`~sentence_transformers.SentenceTransformer` model.

    Raises:
        EmbeddingError: If the model cannot be loaded, or its output dimension
            does not equal :data:`EMBED_DIM` (384).
    """
    # Local, lazy import: keeps CLI / lightweight imports fast.
    from sentence_transformers import SentenceTransformer

    log.info(
        "Loading embedding model '%s' (first run downloads ~90 MB)...", EMBED_MODEL_NAME
    )
    try:
        model = SentenceTransformer(EMBED_MODEL_NAME)
    except Exception as exc:  # network error, corrupt cache, OOM, etc.
        log.error("Failed to load embedding model '%s': %s", EMBED_MODEL_NAME, exc)
        raise EmbeddingError(f"Could not load embedding model '{EMBED_MODEL_NAME}': {exc}") from exc

    # Critical edge case: the model's dimension must match the DB column.
    # Newer sentence-transformers renamed the method, so support both names.
    if hasattr(model, "get_embedding_dimension"):
        dim = model.get_embedding_dimension()
    else:
        dim = model.get_sentence_embedding_dimension()
    if dim != EMBED_DIM:
        raise EmbeddingError(
            f"Model '{EMBED_MODEL_NAME}' outputs {dim}-dim vectors, "
            f"but the schema expects {EMBED_DIM}."
        )

    log.info("Embedding model '%s' loaded (dimension=%d)", EMBED_MODEL_NAME, dim)
    return model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of texts into 384-dim vectors (batched).

    Vectors are L2-normalised so cosine similarity and dot product agree; this
    is harmless for the pgvector cosine operator used in retrieval.

    Args:
        texts: A list of strings to embed.

    Returns:
        A list of vectors (each a list of 384 floats), aligned with ``texts``.
        An empty input list yields an empty list.

    Raises:
        ValueError: If ``texts`` is ``None``.
        EmbeddingError: If encoding fails or the output dimension is wrong.
    """
    # Edge cases: None is a programming error; an empty list is valid (no work).
    if texts is None:
        raise ValueError("embed_texts() received None")
    if len(texts) == 0:
        return []

    model = get_embedding_model()
    try:
        vectors = model.encode(
            texts,
            batch_size=_EMBED_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        log.error("Embedding %d text(s) failed: %s", len(texts), exc)
        raise EmbeddingError(f"Embedding failed: {exc}") from exc

    # Defensive: confirm shape is (n_texts, EMBED_DIM) before returning.
    if vectors.ndim != 2 or vectors.shape[1] != EMBED_DIM:
        raise EmbeddingError(
            f"Unexpected embedding shape {vectors.shape}; expected (*, {EMBED_DIM})"
        )

    log.debug("Embedded %d text(s) into %d-dim vectors", len(texts), EMBED_DIM)
    return vectors.tolist()


def embed_text(text: str) -> List[float]:
    """Embed a single text into one 384-dim vector.

    Convenience wrapper around :func:`embed_texts`.

    Args:
        text: The string to embed.

    Returns:
        A list of 384 floats.

    Raises:
        ValueError: If ``text`` is ``None``.
        EmbeddingError: If encoding fails.
    """
    if text is None:
        raise ValueError("embed_text() received None")
    return embed_texts([text])[0]


# -----------------------------------------------------------------------------
# Cross-encoder re-ranking (Phase 2)
# -----------------------------------------------------------------------------
# After hybrid fusion produces candidate chunks, a cross-encoder scores each
# (query, chunk) pair jointly for a much sharper relevance signal than the
# bi-encoder embeddings alone. Free, local, and loaded once as a singleton.
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankError(RuntimeError):
    """Raised when the cross-encoder fails to load or score."""


@lru_cache(maxsize=1)
def get_cross_encoder() -> "CrossEncoder":
    """Load and return the cross-encoder re-ranker as a process-wide singleton.

    The heavy ``sentence_transformers`` import is done inside the function so
    importing :mod:`helper` stays cheap. ``lru_cache`` guarantees a single load.
    On first ever run the model (~80 MB) is downloaded and cached locally.

    Returns:
        The loaded :class:`~sentence_transformers.CrossEncoder`.

    Raises:
        RerankError: If the model cannot be loaded.
    """
    from sentence_transformers import CrossEncoder

    log.info(
        "Loading cross-encoder re-ranker '%s' (first run downloads ~80 MB)...",
        CROSS_ENCODER_MODEL_NAME,
    )
    try:
        model = CrossEncoder(CROSS_ENCODER_MODEL_NAME)
    except Exception as exc:  # network error, corrupt cache, OOM, etc.
        log.error("Failed to load cross-encoder '%s': %s", CROSS_ENCODER_MODEL_NAME, exc)
        raise RerankError(
            f"Could not load cross-encoder '{CROSS_ENCODER_MODEL_NAME}': {exc}"
        ) from exc

    log.info("Cross-encoder re-ranker '%s' loaded", CROSS_ENCODER_MODEL_NAME)
    return model


def rerank(
    query: str,
    candidates: List[dict],
    top_k: Optional[int] = None,
    text_key: str = "content",
) -> List[dict]:
    """Re-score candidate chunks against a query with the cross-encoder.

    Each candidate dict is copied, annotated with a ``rerank_score`` float, and
    the list is returned sorted by that score in descending order (most relevant
    first). Optionally truncated to the ``top_k`` best.

    Args:
        query: The user query (or rewritten query).
        candidates: List of candidate dicts (e.g. from hybrid retrieval); each
            must contain the text under ``text_key``.
        top_k: If given (> 0), keep only this many top results.
        text_key: The dict key holding each candidate's text (default ``content``).

    Returns:
        A new list of candidate dicts, each with a ``rerank_score``, sorted best
        first. An empty input yields an empty list.

    Raises:
        ValueError: If ``query`` is empty/whitespace.
        RerankError: If the model fails to load or score.
    """
    # Edge case: a query is always required to score pairs.
    if query is None or not str(query).strip():
        raise ValueError("rerank() requires a non-empty query")

    # Edge case: nothing to score -> return early (also avoids a model load).
    if not candidates:
        log.debug("rerank() called with no candidates; returning []")
        return []

    model = get_cross_encoder()

    # Build (query, text) pairs; a missing/None text becomes "" so predict works.
    pairs = [(query, (candidate.get(text_key) or "")) for candidate in candidates]
    try:
        scores = model.predict(pairs)
    except Exception as exc:
        log.error("Cross-encoder prediction failed for %d pair(s): %s", len(pairs), exc)
        raise RerankError(f"Re-ranking failed: {exc}") from exc

    # Attach scores to copies (don't mutate the caller's dicts) and sort.
    reranked = []
    for candidate, score in zip(candidates, scores):
        item = dict(candidate)
        item["rerank_score"] = float(score)
        reranked.append(item)
    reranked.sort(key=lambda c: c["rerank_score"], reverse=True)

    # Edge case: top_k given -> truncate; None / <= 0 -> keep all.
    if top_k is not None and top_k > 0:
        reranked = reranked[:top_k]

    log.debug(
        "Re-ranked %d candidate(s); top rerank_score=%.4f",
        len(reranked),
        reranked[0]["rerank_score"] if reranked else float("nan"),
    )
    return reranked


# -----------------------------------------------------------------------------
# LLM generation (Groq)
# -----------------------------------------------------------------------------
# Groq serves open models (Llama 3 / Mixtral) over an OpenAI-compatible API.
# The model is configurable via the GROQ_MODEL env var. Transient failures
# (rate limit, timeout, connection, 5xx) are retried with exponential backoff;
# permanent failures (bad key, oversized request) fail fast.
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
_GROQ_MAX_ATTEMPTS = 4

# Default system prompt for grounded, refusal-aware answering.
_ANSWER_SYSTEM_PROMPT = (
    "You are a precise assistant for a retrieval-augmented question-answering "
    "system. Answer the user's question using ONLY the provided context. If the "
    "answer is not contained in the context, say you don't know rather than "
    "guessing. Be concise, factual, and do not invent sources."
)


class GroqError(RuntimeError):
    """Raised when a Groq call cannot be completed (config or API failure)."""


def get_groq_model() -> str:
    """Return the Groq model id (``GROQ_MODEL`` env var, or the default)."""
    return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)


@lru_cache(maxsize=1)
def get_groq_client():
    """Create and return the Groq client as a process-wide singleton.

    The ``groq`` package is imported lazily so importing :mod:`helper` for the
    logger/settings stays cheap.

    Returns:
        A configured ``groq.Groq`` client.

    Raises:
        GroqError: If ``GROQ_API_KEY`` is missing or the client cannot init.
    """
    from groq import Groq

    settings = load_settings()
    # Edge case: no API key configured -> fail with a clear message.
    if not settings.groq_api_key:
        raise GroqError("GROQ_API_KEY is not set in the environment/.env")

    try:
        client = Groq(api_key=settings.groq_api_key)
    except Exception as exc:
        raise GroqError(f"Could not initialise Groq client: {exc}") from exc

    log.info("Groq client initialised (default model: %s)", get_groq_model())
    return client


def _is_retryable_groq_error(exc: BaseException) -> bool:
    """Return True for transient Groq errors worth retrying.

    Rate-limit (429), connection, timeout, and 5xx server errors are retryable;
    authentication and bad-request errors are not. The groq error classes are
    imported lazily and matched by class name to avoid a hard import here.
    """
    name = type(exc).__name__
    return name in (
        "RateLimitError",
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "APIStatusError",
    )


def _groq_chat_completion(messages, model: str, temperature: float, max_tokens: int):
    """Call Groq chat completion with tenacity retries on transient errors."""
    client = get_groq_client()
    retryer = Retrying(
        reraise=True,
        stop=stop_after_attempt(_GROQ_MAX_ATTEMPTS),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        retry=retry_if_exception(_is_retryable_groq_error),
        before_sleep=before_sleep_log(log, logging.WARNING),
    )
    return retryer(
        lambda: client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    )


def groq_generate(
    messages: List[dict],
    *,
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> dict:
    """Run a Groq chat completion and return the text plus token usage.

    Args:
        messages: Chat messages as ``[{"role": ..., "content": ...}, ...]``.
        model: Model id override (defaults to :func:`get_groq_model`).
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.

    Returns:
        ``{"text", "model", "finish_reason", "prompt_tokens",
        "completion_tokens", "total_tokens"}``.

    Raises:
        ValueError: If ``messages`` is empty.
        GroqError: On auth failure, oversized context, exhausted retries, an
            empty completion, or any other API error.
    """
    if not messages:
        raise ValueError("groq_generate() requires at least one message")

    resolved_model = model or get_groq_model()

    try:
        completion = _groq_chat_completion(messages, resolved_model, temperature, max_tokens)
    except Exception as exc:
        # Classify by error type name for a clearer message (no hard import).
        name = type(exc).__name__
        if "Authentication" in name:
            raise GroqError("Groq authentication failed - check GROQ_API_KEY") from exc
        if "BadRequest" in name:
            raise GroqError(f"Groq rejected the request (context too long?): {exc}") from exc
        if "RateLimit" in name:
            raise GroqError(f"Groq rate limit exceeded after retries: {exc}") from exc
        raise GroqError(f"Groq generation failed: {exc}") from exc

    # Edge case: a response with no choices or empty content.
    choice = completion.choices[0] if getattr(completion, "choices", None) else None
    text = (choice.message.content or "").strip() if choice and choice.message else ""
    if not text:
        raise GroqError("Groq returned an empty completion")

    usage = getattr(completion, "usage", None)
    result = {
        "text": text,
        "model": resolved_model,
        "finish_reason": getattr(choice, "finish_reason", None),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }
    log.debug(
        "Groq generated %s token(s) with %s",
        result["total_tokens"],
        resolved_model,
    )
    return result


def generate_answer(
    question: str,
    context: str,
    *,
    system_prompt: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> dict:
    """Generate a grounded answer to a question from retrieved context.

    Builds a system+user message pair (instructing the model to answer only
    from the context and to refuse when unsure) and calls :func:`groq_generate`.

    Args:
        question: The user question.
        context: The assembled retrieval context.
        system_prompt: Optional override of the default grounded-answer prompt.
        model/temperature/max_tokens: Passed through to :func:`groq_generate`.

    Returns:
        The :func:`groq_generate` result dict (``text`` holds the answer).

    Raises:
        ValueError: If ``question`` is empty/whitespace.
        GroqError: On any Groq failure (see :func:`groq_generate`).
    """
    if not question or not str(question).strip():
        raise ValueError("generate_answer() requires a non-empty question")

    system = system_prompt or _ANSWER_SYSTEM_PROMPT
    user = f"Context:\n{context or '(no context provided)'}\n\nQuestion: {question}\n\nAnswer:"
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return groq_generate(messages, model=model, temperature=temperature, max_tokens=max_tokens)


# -----------------------------------------------------------------------------
# F1 - Query rewriting / HyDE
# -----------------------------------------------------------------------------
# Two optional pre-retrieval transforms, both toggleable (so Phase 5 can A/B):
#   * 'rewrite' -> the LLM rewrites the query for better keyword/semantic recall.
#   * 'hyde'    -> the LLM writes a hypothetical answer passage; that passage is
#                  embedded instead of the raw query (Hypothetical Document
#                  Embeddings). Often improves recall on vague questions.
# On ANY failure we fall back to the original query so the pipeline never breaks.
QUERY_REWRITE_METHODS = ("rewrite", "hyde")

_REWRITE_SYSTEM_PROMPT = (
    "You rewrite a user's search query to maximise document-retrieval quality. "
    "Expand abbreviations, add key synonyms, and phrase it as a single clear, "
    "complete question. Return ONLY the rewritten query - no preamble, quotes, "
    "or explanation."
)
_HYDE_SYSTEM_PROMPT = (
    "You are given a question. Write a short, factual, hypothetical passage "
    "(2-4 sentences) that would directly answer it, as if excerpted from a "
    "relevant reference document. Return ONLY the passage - no preamble."
)


def rewrite_query(query: str, *, method: str = "rewrite", enabled: bool = True) -> Dict[str, Any]:
    """Optionally transform a query for retrieval (F1), with safe fallback.

    Args:
        query: The original user query.
        method: ``'rewrite'`` (LLM query rewrite) or ``'hyde'`` (hypothetical
            answer passage to embed instead of the query).
        enabled: Master toggle. When ``False`` the query passes through
            unchanged (this is the A/B "off" arm for Phase 5).

    Returns:
        A dict::

            {
              "text": str,               # the text to embed downstream
              "rewritten": Optional[str],# stored in queries.rewritten_query; None if off/failed
              "method": Optional[str],   # which method was applied, else None
            }

    Raises:
        ValueError: If ``query`` is empty/whitespace, or ``method`` is unknown.
    """
    # Edge case: a query is always required.
    if query is None or not str(query).strip():
        raise ValueError("rewrite_query() requires a non-empty query")

    # Toggle OFF -> pass the original query straight through (no LLM call).
    if not enabled:
        return {"text": query, "rewritten": None, "method": None}

    if method not in QUERY_REWRITE_METHODS:
        raise ValueError(
            f"Unknown rewrite method {method!r}; expected one of {QUERY_REWRITE_METHODS}"
        )

    system = _HYDE_SYSTEM_PROMPT if method == "hyde" else _REWRITE_SYSTEM_PROMPT
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": query},
    ]

    # Edge case: any LLM failure -> fall back to the original query (never break
    # the pipeline just because a pre-retrieval nicety failed).
    try:
        result = groq_generate(messages, temperature=0.3, max_tokens=256)
        new_text = (result.get("text") or "").strip()
    except Exception as exc:
        log.warning("Query %s failed (%s); falling back to original query", method, exc)
        return {"text": query, "rewritten": None, "method": None}

    # Edge case: empty LLM output -> fall back.
    if not new_text:
        log.warning("Query %s produced empty output; falling back to original", method)
        return {"text": query, "rewritten": None, "method": None}

    log.debug("Query %s: %r -> %r", method, query, new_text)
    return {"text": new_text, "rewritten": new_text, "method": method}


# -----------------------------------------------------------------------------
# Hybrid fusion & context assembly (Phase 2)
# -----------------------------------------------------------------------------
# fuse_candidates() combines the semantic (pgvector cosine) and keyword
# (Postgres ts_rank) scores of retrieved chunks into a single ranking using a
# tunable alpha weight, after min-max normalising each score type so they are
# comparable. assemble_context() then packs the top chunks into an LLM context
# window within a character budget, de-duplicating and labelling each block so
# the answer can cite them (F4).
DEFAULT_ALPHA = 0.5                    # 0 = keyword-only, 1 = semantic-only
DEFAULT_CONTEXT_MAX_CHARS = 6000       # rough budget for the assembled context


def _min_max_normalize(values: Dict[int, Optional[float]]) -> Dict[int, float]:
    """Min-max normalise a mapping of index -> score into [0, 1].

    Missing (``None``) scores become 0.0. When every present score is equal
    (zero range) they all normalise to 1.0 (all equally top). When no scores are
    present at all, everything is 0.0.
    """
    present = [v for v in values.values() if v is not None]
    if not present:
        return {k: 0.0 for k in values}
    low, high = min(present), max(present)
    span = high - low
    normalized: Dict[int, float] = {}
    for key, value in values.items():
        if value is None:
            normalized[key] = 0.0
        elif span == 0:
            normalized[key] = 1.0
        else:
            normalized[key] = (value - low) / span
    return normalized


def fuse_candidates(
    candidates: List[dict],
    alpha: float = DEFAULT_ALPHA,
    sem_key: str = "sem_score",
    kw_key: str = "kw_score",
    id_key: str = "chunk_id",
) -> List[dict]:
    """Fuse semantic + keyword candidate scores into one ranked list.

    Steps: (1) de-duplicate by ``id_key``, keeping the max of each score type;
    (2) min-max normalise semantic and keyword scores independently;
    (3) fuse with ``fused = alpha*sem_norm + (1-alpha)*kw_norm``; (4) sort by
    ``fused_score`` descending. Input dicts are copied (never mutated).

    Args:
        candidates: Rows from hybrid retrieval; each may carry ``sem_key`` and/or
            ``kw_key`` (a missing score is treated as absent).
        alpha: Semantic weight in ``[0, 1]`` (clamped if out of range).
        sem_key/kw_key/id_key: Field names for the two scores and the chunk id.

    Returns:
        A new list of candidate dicts, each annotated with ``sem_norm``,
        ``kw_norm`` and ``fused_score``, sorted best-first. Empty input -> [].
    """
    # Edge case: nothing to fuse.
    if not candidates:
        return []

    # Edge case: clamp an out-of-range alpha rather than failing the query.
    if alpha < 0 or alpha > 1:
        log.warning("alpha %.3f out of [0,1]; clamping", alpha)
        alpha = min(1.0, max(0.0, alpha))

    # 1. Merge duplicates by id (a chunk may appear in both result sets).
    merged: Dict[Any, dict] = {}
    order: List[Any] = []
    for candidate in candidates:
        cid = candidate.get(id_key)
        # Fall back to object identity when a chunk has no id (defensive).
        key = cid if cid is not None else id(candidate)
        if key not in merged:
            merged[key] = dict(candidate)
            order.append(key)
        else:
            existing = merged[key]
            for score_key in (sem_key, kw_key):
                new_value = candidate.get(score_key)
                old_value = existing.get(score_key)
                if new_value is not None and (old_value is None or new_value > old_value):
                    existing[score_key] = new_value

    items = [merged[key] for key in order]

    # 2. Normalise each score type across the merged set.
    sem_norm = _min_max_normalize({i: items[i].get(sem_key) for i in range(len(items))})
    kw_norm = _min_max_normalize({i: items[i].get(kw_key) for i in range(len(items))})

    # 3. Fuse.
    for i, item in enumerate(items):
        item["sem_norm"] = sem_norm[i]
        item["kw_norm"] = kw_norm[i]
        item["fused_score"] = alpha * sem_norm[i] + (1 - alpha) * kw_norm[i]

    # 4. Rank best-first.
    items.sort(key=lambda c: c["fused_score"], reverse=True)

    log.debug(
        "Fused %d row(s) -> %d unique candidate(s) (alpha=%.2f)",
        len(candidates),
        len(items),
        alpha,
    )
    return items


def assemble_context(
    candidates: List[dict],
    max_chars: int = DEFAULT_CONTEXT_MAX_CHARS,
    text_key: str = "content",
    id_key: str = "chunk_id",
) -> Dict[str, Any]:
    """Pack ranked chunks into an LLM context string within a char budget.

    Chunks are consumed in the given order (assumed already relevance-ranked),
    de-duplicated by ``id_key``, and each is prefixed with a numbered source
    header ``[n] (filename, p.X):`` so the model can cite it (F4). Adding stops
    once the budget is reached; the first chunk is always included (truncated if
    it alone exceeds the budget).

    Args:
        candidates: Ranked candidate dicts (e.g. re-ranker output).
        max_chars: Character budget for the assembled context (must be > 0).
        text_key: Field holding each chunk's text.
        id_key: Field holding the chunk id (used for de-duplication).

    Returns:
        ``{"context": str, "used": [candidate, ...], "num_used": int}`` where
        ``used[i]`` corresponds to source marker ``[i+1]`` in the context.

    Raises:
        ValueError: If ``max_chars`` <= 0.
    """
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")

    # Edge case: nothing to assemble.
    if not candidates:
        return {"context": "", "used": [], "num_used": 0}

    seen_ids = set()
    used: List[dict] = []
    blocks: List[str] = []
    total = 0

    for candidate in candidates:
        cid = candidate.get(id_key)
        if cid is not None and cid in seen_ids:
            continue  # de-duplicate

        text = (candidate.get(text_key) or "").strip()
        if not text:
            continue  # skip empty chunks

        filename = candidate.get("filename", "unknown")
        page = candidate.get("page_number")
        source = filename + (f", p.{page}" if page is not None else "")
        header = f"[{len(used) + 1}] ({source}):\n"

        remaining = max_chars - total
        # Not enough room left for a meaningful block -> stop.
        if remaining <= len(header) + 20 and used:
            break

        block = header + text
        # Edge case: a single oversized block -> truncate its text to fit.
        if len(block) > remaining:
            allowed_text = max(0, remaining - len(header) - 4)
            block = header + text[:allowed_text].rstrip() + " ..."

        blocks.append(block)
        total += len(block) + 2  # +2 accounts for the block separator
        if cid is not None:
            seen_ids.add(cid)
        used.append(candidate)

        if total >= max_chars:
            break

    context = "\n\n".join(blocks)
    log.debug(
        "Assembled context: %d chunk(s), %d chars (budget %d)",
        len(used),
        len(context),
        max_chars,
    )
    return {"context": context, "used": used, "num_used": len(used)}


# -----------------------------------------------------------------------------
# F4 - Citation extraction (answer -> source chunk spans)
# -----------------------------------------------------------------------------
# Maps each answer sentence to the source chunk that best supports it, by word
# overlap, and records the sentence's character span in the answer. The React UI
# can then highlight the exact grounded sentence and link it to its source.
_WORD_RE = re.compile(r"[a-z0-9]+")
# Split on sentence terminators / newlines while keeping character offsets.
_SENTENCE_SPAN_RE = re.compile(r"[^.!?\n]+[.!?]?")
_CITATION_MIN_OVERLAP = 2  # min shared significant words to claim grounding


def _significant_tokens(text: str) -> set:
    """Return the set of lowercase word tokens of length >= 3."""
    return {w for w in _WORD_RE.findall((text or "").lower()) if len(w) >= 3}


def extract_citations(
    answer: str,
    used_chunks: List[dict],
    text_key: str = "content",
    min_overlap: int = _CITATION_MIN_OVERLAP,
) -> List[Dict[str, Any]]:
    """Map answer sentences to their most likely source chunk (F4).

    For each sentence in ``answer``, the chunk with the most shared significant
    words is chosen (if the overlap meets ``min_overlap``); a citation records
    the chunk id, filename, and the sentence's ``[start, end)`` character span
    within the answer.

    Args:
        answer: The generated answer text.
        used_chunks: The chunks that were in the LLM context (from
            :func:`assemble_context`'s ``used`` list).
        text_key: Field holding each chunk's text.
        min_overlap: Minimum shared-word count to attribute a sentence.

    Returns:
        A JSON-serialisable list of ``{chunk_id, filename, start, end}`` dicts
        (empty when nothing can be grounded).
    """
    # Edge cases: nothing to ground or nothing to ground against.
    if not answer or not answer.strip() or not used_chunks:
        return []

    answer_len = len(answer)
    chunk_tokens = [_significant_tokens(chunk.get(text_key, "")) for chunk in used_chunks]

    citations: List[Dict[str, Any]] = []
    for match in _SENTENCE_SPAN_RE.finditer(answer):
        raw = match.group()
        sentence = raw.strip()
        if not sentence:
            continue

        sentence_tokens = _significant_tokens(sentence)
        if not sentence_tokens:
            continue

        # Find the best-overlapping source chunk.
        best_index, best_overlap = -1, 0
        for index, tokens in enumerate(chunk_tokens):
            overlap = len(sentence_tokens & tokens)
            if overlap > best_overlap:
                best_overlap, best_index = overlap, index

        if best_index < 0 or best_overlap < min_overlap:
            continue  # this sentence could not be grounded -> no citation

        # Character span of the trimmed sentence within the answer (clamped).
        lead = len(raw) - len(raw.lstrip())
        trail = len(raw) - len(raw.rstrip())
        start = max(0, min(match.start() + lead, answer_len))
        end = max(start, min(match.end() - trail, answer_len))

        source = used_chunks[best_index]
        citations.append(
            {
                "chunk_id": source.get("chunk_id"),
                "filename": source.get("filename"),
                "start": start,
                "end": end,
            }
        )

    log.debug("Extracted %d citation(s) from a %d-char answer", len(citations), answer_len)
    return citations


# -----------------------------------------------------------------------------
# F5 - Cost & latency estimation
# -----------------------------------------------------------------------------
# Groq returns real token usage; estimate_tokens() is only a fallback. Costs use
# an approximate per-million-token price table; unknown models cost 0. Timing
# helpers standardise millisecond measurement for the per-stage F5 columns.
_GROQ_PRICING_PER_MILLION = {
    # model id -> (input $/1M tokens, output $/1M tokens) - approximate.
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}


def estimate_tokens(text: str) -> int:
    """Roughly estimate token count from text (~4 chars/token). Fallback only."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def estimate_cost(
    model: str,
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
) -> float:
    """Estimate the USD cost of a generation from token counts.

    Args:
        model: The model id used.
        prompt_tokens: Prompt (input) tokens; ``None`` treated as 0.
        completion_tokens: Completion (output) tokens; ``None`` treated as 0.

    Returns:
        Estimated cost in USD (0.0 for an unknown model - no pricing).
    """
    pricing = _GROQ_PRICING_PER_MILLION.get(model)
    if not pricing:
        # Edge case: unknown model -> no pricing info -> 0.
        return 0.0
    input_rate, output_rate = pricing
    prompt = prompt_tokens or 0
    completion = completion_tokens or 0
    cost = (prompt / 1_000_000) * input_rate + (completion / 1_000_000) * output_rate
    return round(cost, 8)


def now_perf() -> float:
    """Return a high-resolution performance counter (seconds)."""
    return time.perf_counter()


def ms_since(start: float) -> int:
    """Return whole milliseconds elapsed since a :func:`now_perf` timestamp."""
    return int((time.perf_counter() - start) * 1000)


# -----------------------------------------------------------------------------
# F8 - Cache key
# -----------------------------------------------------------------------------
def build_cache_key(
    query: str,
    filters: Optional[Dict[str, Any]] = None,
    config_id: Optional[str] = None,
) -> str:
    """Build a stable cache key from a normalized query + filters + config.

    The query is lowercased and whitespace-collapsed, filters are serialised
    with sorted keys, and the active config id is included, so that equivalent
    requests map to the same key. The composite is hashed (SHA-256) to keep keys
    bounded in size.

    Args:
        query: The user query (before or after rewriting - caller's choice).
        filters: Optional F3 filter dict.
        config_id: Optional active retrieval config id.

    Returns:
        A 64-char hex digest usable as a cache key.
    """
    norm_query = re.sub(r"\s+", " ", (query or "").strip().lower())
    # sort_keys makes {a,b} and {b,a} identical; default=str tolerates dates/UUIDs.
    norm_filters = json.dumps(filters or {}, sort_keys=True, default=str)
    norm_config = str(config_id) if config_id is not None else "default"
    composite = f"{norm_query}||{norm_filters}||{norm_config}"
    return hashlib.sha256(composite.encode("utf-8")).hexdigest()


# Default number of cached responses; overridable via the CACHE_MAXSIZE env var.
DEFAULT_CACHE_MAXSIZE = 256


class ResponseCache:
    """A thread-safe, size-bounded LRU cache for query responses (F8).

    Used to skip retrieval + generation for repeated queries. Values are
    deep-copied on both set and get so neither the caller nor the cache can
    mutate the other's data. Least-recently-used entries are evicted once the
    cache exceeds ``maxsize``.
    """

    def __init__(self, maxsize: int = DEFAULT_CACHE_MAXSIZE) -> None:
        """Create a cache holding up to ``maxsize`` entries.

        Raises:
            ValueError: If ``maxsize`` is not a positive integer.
        """
        if not isinstance(maxsize, int) or maxsize <= 0:
            raise ValueError(f"maxsize must be a positive integer, got {maxsize!r}")
        self._maxsize = maxsize
        self._store: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Any]:
        """Return a deep copy of the cached value, or ``None`` on a miss.

        A hit refreshes the entry's recency (moves it to most-recent).
        """
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)  # mark as most-recently used
                self._hits += 1
                return copy.deepcopy(self._store[key])
            self._misses += 1
            return None

    def set(self, key: str, value: Any) -> None:
        """Store a deep copy of ``value`` under ``key``, evicting LRU if needed."""
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = copy.deepcopy(value)
            # Evict least-recently-used entries until within budget.
            while len(self._store) > self._maxsize:
                evicted_key, _ = self._store.popitem(last=False)
                log.debug("Cache evicted LRU entry %s", evicted_key[:12])

    def clear(self) -> None:
        """Empty the cache (does not reset hit/miss counters)."""
        with self._lock:
            self._store.clear()

    def stats(self) -> Dict[str, int]:
        """Return ``{size, maxsize, hits, misses}`` for observability."""
        with self._lock:
            return {
                "size": len(self._store),
                "maxsize": self._maxsize,
                "hits": self._hits,
                "misses": self._misses,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


@lru_cache(maxsize=1)
def get_response_cache() -> ResponseCache:
    """Return the process-wide response cache singleton (F8).

    Size comes from ``CACHE_MAXSIZE`` (env) or :data:`DEFAULT_CACHE_MAXSIZE`.
    An invalid/non-positive value falls back to the default with a warning.
    """
    raw = os.getenv("CACHE_MAXSIZE")
    maxsize = DEFAULT_CACHE_MAXSIZE
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                maxsize = parsed
            else:
                log.warning("CACHE_MAXSIZE %r <= 0; using default %d", raw, DEFAULT_CACHE_MAXSIZE)
        except ValueError:
            log.warning("CACHE_MAXSIZE %r is not an integer; using default %d", raw, DEFAULT_CACHE_MAXSIZE)
    log.info("Response cache initialised (maxsize=%d)", maxsize)
    return ResponseCache(maxsize=maxsize)


# -----------------------------------------------------------------------------
# Text extraction (PDF / DOCX / CSV / TXT)
# -----------------------------------------------------------------------------
# Supported source formats (must match the DB CHECK constraint on file_type).
SUPPORTED_FILE_TYPES = ("pdf", "docx", "txt", "csv")

# Encodings tried, in order, when decoding TXT/CSV bytes. 'latin-1' never fails
# (it maps every byte), so it is the final safety net.
_TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


class ExtractionError(RuntimeError):
    """Raised when a document cannot be parsed or yields no usable text.

    The ingestion orchestrator catches this and marks the document as
    ``failed`` with the message stored in ``documents.error_message``.
    """


@dataclass(frozen=True)
class TextSegment:
    """A contiguous piece of extracted text plus its source page.

    Attributes:
        text: The (already whitespace-normalised) text of the segment.
        page_number: 1-based page number for PDFs; ``None`` for DOCX/TXT/CSV.
    """

    text: str
    page_number: Optional[int]


def normalize_whitespace(text: str) -> str:
    """Clean extracted text without destroying paragraph structure.

    Normalises line endings, collapses runs of spaces/tabs, trims trailing
    spaces on each line, and collapses 3+ blank lines to a single blank line.
    Paragraph breaks are preserved so the sentence/recursive chunkers (Task 7)
    still have boundaries to work with.

    Args:
        text: Raw extracted text (may be ``None``).

    Returns:
        Cleaned text (empty string if the input was ``None``/empty).
    """
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)        # collapse spaces/tabs
    text = re.sub(r" *\n *", "\n", text)         # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)       # cap blank runs at one blank line
    return text.strip()


def _decode_bytes(data: bytes) -> str:
    """Decode raw bytes to text, trying several encodings in turn.

    Args:
        data: Raw file bytes.

    Returns:
        The decoded string. Falls back to ``latin-1`` (lossless byte mapping)
        so this never raises on decoding.
    """
    for encoding in _TEXT_ENCODINGS:
        try:
            decoded = data.decode(encoding)
            log.debug("Decoded %d bytes using %s", len(data), encoding)
            return decoded
        except UnicodeDecodeError:
            continue
    # Should be unreachable because latin-1 accepts any byte, but be safe.
    return data.decode("latin-1", errors="replace")


def _extract_pdf(data: bytes) -> List[TextSegment]:
    """Extract text from a PDF, one segment per page (PyMuPDF).

    Args:
        data: Raw PDF bytes.

    Returns:
        A list of :class:`TextSegment`, one per page that has text.

    Raises:
        ExtractionError: If the PDF is corrupt or password-protected.
    """
    import fitz  # PyMuPDF, imported lazily

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupt / not a real PDF
        raise ExtractionError(f"Could not open PDF: {exc}") from exc

    try:
        # Edge case: encrypted PDF. Try an empty password; if that fails the
        # file is genuinely password-protected -> we cannot read it.
        if doc.needs_pass and not doc.authenticate(""):
            raise ExtractionError("PDF is password-protected / encrypted")

        segments: List[TextSegment] = []
        for index in range(doc.page_count):
            page = doc.load_page(index)
            cleaned = normalize_whitespace(page.get_text("text"))
            if cleaned:  # skip image-only / blank pages
                segments.append(TextSegment(text=cleaned, page_number=index + 1))
        return segments
    finally:
        doc.close()


def _extract_docx(data: bytes) -> List[TextSegment]:
    """Extract text from a DOCX file (paragraphs + tables), python-docx.

    Args:
        data: Raw DOCX bytes.

    Returns:
        A single-segment list (page_number is ``None`` for DOCX).

    Raises:
        ExtractionError: If the file is not a valid DOCX.
    """
    from docx import Document  # imported lazily

    try:
        document = Document(io.BytesIO(data))
    except Exception as exc:  # not a valid docx / corrupt zip package
        raise ExtractionError(f"Could not open DOCX: {exc}") from exc

    parts: List[str] = [p.text for p in document.paragraphs]
    # Include table cell text so tabular content is not lost.
    for table in document.tables:
        for row in table.rows:
            parts.append(" ".join(cell.text for cell in row.cells))

    cleaned = normalize_whitespace("\n".join(parts))
    return [TextSegment(text=cleaned, page_number=None)] if cleaned else []


def _extract_csv(data: bytes) -> List[TextSegment]:
    """Extract text from a CSV file, one row -> "col: value, ..." (pandas).

    Args:
        data: Raw CSV bytes.

    Returns:
        A single-segment list (page_number is ``None`` for CSV).

    Raises:
        ExtractionError: If the CSV cannot be parsed.
    """
    import pandas as pd  # imported lazily

    def _read(encoding: str):
        return pd.read_csv(io.BytesIO(data), encoding=encoding, dtype=str, keep_default_na=False)

    try:
        try:
            frame = _read("utf-8")
        except UnicodeDecodeError:
            # Edge case: non-UTF-8 CSV -> retry with a permissive encoding.
            frame = _read("latin-1")
    except pd.errors.EmptyDataError as exc:
        raise ExtractionError("CSV file has no data") from exc
    except Exception as exc:  # malformed CSV, parser errors, etc.
        raise ExtractionError(f"Could not parse CSV: {exc}") from exc

    if frame.empty:
        return []

    # Render each row as "column: value" pairs so headers give the values meaning.
    lines = [
        ", ".join(f"{col}: {row[col]}" for col in frame.columns)
        for _, row in frame.iterrows()
    ]
    cleaned = normalize_whitespace("\n".join(lines))
    return [TextSegment(text=cleaned, page_number=None)] if cleaned else []


def _extract_txt(data: bytes) -> List[TextSegment]:
    """Extract text from a plain-text file (encoding-safe).

    Args:
        data: Raw TXT bytes.

    Returns:
        A single-segment list (page_number is ``None`` for TXT).
    """
    cleaned = normalize_whitespace(_decode_bytes(data))
    return [TextSegment(text=cleaned, page_number=None)] if cleaned else []


# Dispatch table: file_type -> extractor function.
_EXTRACTORS = {
    "pdf": _extract_pdf,
    "docx": _extract_docx,
    "csv": _extract_csv,
    "txt": _extract_txt,
}


def extract_text(data: bytes, file_type: str, filename: str = "") -> List[TextSegment]:
    """Extract text segments from raw file bytes for a supported file type.

    NOTE: OCR is deliberately out of scope for Phase 1. A scanned/image-only
    PDF yields no text and is reported as a failure rather than being OCR'd.

    Args:
        data: Raw file bytes.
        file_type: One of ``pdf``/``docx``/``txt``/``csv`` (leading dot ok).
        filename: Original filename, used only for clearer log/error messages.

    Returns:
        A non-empty list of :class:`TextSegment`.

    Raises:
        ExtractionError: If the file is empty, the type is unsupported, parsing
            fails, or no extractable text is found (e.g. a scanned PDF).
    """
    # Edge case: empty / missing file.
    if not data:
        raise ExtractionError(f"File '{filename or file_type}' is empty (0 bytes)")

    normalized_type = (file_type or "").lower().lstrip(".")
    if normalized_type not in _EXTRACTORS:
        raise ExtractionError(f"Unsupported file type: {file_type!r}")

    segments = _EXTRACTORS[normalized_type](data)

    # Edge case: parser succeeded but produced no usable text (scanned PDF,
    # empty document, image-only pages, ...).
    if not segments or all(not seg.text.strip() for seg in segments):
        raise ExtractionError(
            f"No extractable text found in '{filename or file_type}' "
            "(possibly a scanned/image-only or empty document; OCR is not supported)"
        )

    total_chars = sum(len(seg.text) for seg in segments)
    log.info(
        "Extracted %d segment(s), %d chars from '%s' (%s)",
        len(segments),
        total_chars,
        filename or "<bytes>",
        normalized_type,
    )
    return segments


def infer_file_type(filename: str) -> str:
    """Return the lowercase extension (no dot) of a filename, e.g. 'pdf'."""
    return os.path.splitext(filename)[1].lower().lstrip(".")


def extract_document(path: str) -> List[TextSegment]:
    """Read a file from disk and extract its text segments.

    Convenience wrapper used by corpus bulk-loading; the file type is inferred
    from the filename extension.

    Args:
        path: Path to the document on disk.

    Returns:
        A non-empty list of :class:`TextSegment`.

    Raises:
        ExtractionError: If the path is missing/unreadable or extraction fails.
    """
    if not os.path.isfile(path):
        raise ExtractionError(f"File not found: {path}")
    file_type = infer_file_type(path)
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        raise ExtractionError(f"Could not read file '{path}': {exc}") from exc
    return extract_text(data, file_type, filename=os.path.basename(path))


# -----------------------------------------------------------------------------
# Chunking (fixed / sentence / recursive)
# -----------------------------------------------------------------------------
# Chunk size and overlap are measured in CHARACTERS (matches chunks.char_count).
# These defaults are sensible for all-MiniLM-L6-v2; Phase 5 will sweep them.
CHUNK_STRATEGIES = ("fixed", "sentence", "recursive")
DEFAULT_CHUNK_STRATEGY = "recursive"
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64

# Separator hierarchy used by the recursive splitter, from coarsest to finest.
_RECURSIVE_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class ChunkingError(RuntimeError):
    """Raised when chunking produces no usable chunks."""


@dataclass(frozen=True)
class Chunk:
    """A single chunk ready to be embedded and stored.

    Attributes:
        text: The chunk text.
        chunk_index: 0-based position within the whole document.
        char_count: Number of characters in ``text``.
        page_number: Source page for PDFs; ``None`` for DOCX/TXT/CSV.
    """

    text: str
    chunk_index: int
    char_count: int
    page_number: Optional[int]


def _split_fixed(text: str, size: int) -> List[str]:
    """Split text into consecutive fixed-size windows (no overlap here)."""
    return [text[i : i + size] for i in range(0, len(text), size)]


def _split_into_sentences(text: str) -> List[str]:
    """Split text into sentences on ``.!?`` boundaries.

    Falls back to the whole text as a single "sentence" when there are no
    detectable boundaries.
    """
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [p.strip() for p in parts if p.strip()]
    return sentences or [text.strip()]


def _split_sentence(text: str, size: int) -> List[str]:
    """Group sentences greedily into chunks no larger than ``size``.

    A single sentence longer than ``size`` is hard-split with the fixed splitter
    so no chunk ever wildly exceeds the target size.
    """
    chunks: List[str] = []
    current = ""
    for sentence in _split_into_sentences(text):
        # Edge case: an oversized single sentence.
        if len(sentence) > size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_fixed(sentence, size))
            continue
        if current and len(current) + 1 + len(sentence) > size:
            chunks.append(current)
            current = sentence
        else:
            current = sentence if not current else f"{current} {sentence}"
    if current:
        chunks.append(current)
    return chunks


def _split_recursive(text: str, size: int, separators: Optional[List[str]] = None) -> List[str]:
    """Recursively split text on a separator hierarchy to fit ``size``.

    Tries the coarsest separator that occurs in the text, packs the resulting
    pieces greedily up to ``size``, and recurses into any single piece that is
    still too large. The final fallback is a hard character split.
    """
    if separators is None:
        separators = _RECURSIVE_SEPARATORS

    # Base case: already small enough.
    if len(text) <= size:
        return [text]

    # Pick the first separator present in the text (or the empty-string fallback).
    sep = ""
    remaining: List[str] = []
    for i, candidate in enumerate(separators):
        if candidate == "":
            sep = ""
            remaining = []
            break
        if candidate in text:
            sep = candidate
            remaining = separators[i + 1 :]
            break

    # No usable separator left -> hard split by characters.
    if sep == "":
        return _split_fixed(text, size)

    parts = text.split(sep)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    sep_len = len(sep)

    for part in parts:
        part_len = len(part)
        if part_len > size:
            # Flush what we have, then recurse into the oversized part.
            if current:
                chunks.append(sep.join(current))
                current, current_len = [], 0
            chunks.extend(_split_recursive(part, size, remaining if remaining else [""]))
        else:
            projected = current_len + part_len + (sep_len if current else 0)
            if projected > size and current:
                chunks.append(sep.join(current))
                current, current_len = [part], part_len
            else:
                current.append(part)
                current_len = projected

    if current:
        chunks.append(sep.join(current))
    return chunks


def _apply_overlap(pieces: List[str], overlap: int) -> List[str]:
    """Prepend the trailing ``overlap`` chars of each chunk to the next one.

    This gives every strategy a uniform, character-based overlap. With a single
    piece (or overlap 0) the input is returned unchanged.
    """
    if overlap <= 0 or len(pieces) <= 1:
        return pieces
    result = [pieces[0]]
    for i in range(1, len(pieces)):
        tail = pieces[i - 1][-overlap:]
        result.append(tail + pieces[i])
    return result


def _base_split(text: str, strategy: str, size: int) -> List[str]:
    """Dispatch to the requested strategy's (overlap-free) splitter."""
    if strategy == "fixed":
        return _split_fixed(text, size)
    if strategy == "sentence":
        return _split_sentence(text, size)
    # recursive (validated by the caller)
    return _split_recursive(text, size)


def chunk_segments(
    segments: List[TextSegment],
    strategy: str = DEFAULT_CHUNK_STRATEGY,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Chunk]:
    """Chunk extracted text segments into overlapping, indexed chunks.

    Each segment is chunked independently so overlap never bleeds across a page
    boundary; the resulting chunks are then numbered 0..N-1 across the whole
    document, carrying each segment's ``page_number``.

    Args:
        segments: Output of :func:`extract_text` / :func:`extract_document`.
        strategy: One of ``fixed`` / ``sentence`` / ``recursive``.
        chunk_size: Target maximum chunk length in characters (> 0).
        chunk_overlap: Overlap length in characters.

    Returns:
        A non-empty list of :class:`Chunk`.

    Raises:
        ValueError: If ``strategy`` is unknown or ``chunk_size`` <= 0.
        ChunkingError: If no non-empty chunks are produced.
    """
    # --- validate strategy & size ----------------------------------------
    if strategy not in CHUNK_STRATEGIES:
        raise ValueError(
            f"Unknown chunk strategy {strategy!r}; expected one of {CHUNK_STRATEGIES}"
        )
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")

    # --- normalise overlap (edge cases) ----------------------------------
    overlap = chunk_overlap
    if overlap < 0:
        log.warning("chunk_overlap %d < 0; clamping to 0", overlap)
        overlap = 0
    if overlap >= chunk_size:
        # Prevents pathological tiny-step chunking / runaway chunk counts.
        clamped = chunk_size // 2
        log.warning(
            "chunk_overlap %d >= chunk_size %d; clamping overlap to %d",
            overlap,
            chunk_size,
            clamped,
        )
        overlap = clamped

    # --- build chunks -----------------------------------------------------
    chunks: List[Chunk] = []
    index = 0
    for segment in segments:
        text = segment.text.strip()
        if not text:  # skip empty/whitespace-only segments
            continue

        pieces = _apply_overlap(_base_split(text, strategy, chunk_size), overlap)
        for piece in pieces:
            piece = piece.strip()
            if not piece:  # skip empty/whitespace-only chunks
                continue
            chunks.append(
                Chunk(
                    text=piece,
                    chunk_index=index,
                    char_count=len(piece),
                    page_number=segment.page_number,
                )
            )
            index += 1

    # Edge case: everything was whitespace -> nothing to store.
    if not chunks:
        raise ChunkingError("Chunking produced no non-empty chunks")

    log.info(
        "Produced %d chunk(s) [strategy=%s, size=%d, overlap=%d]",
        len(chunks),
        strategy,
        chunk_size,
        overlap,
    )
    return chunks


def chunk_text(
    text: str,
    strategy: str = DEFAULT_CHUNK_STRATEGY,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Chunk]:
    """Chunk a single raw string (page_number will be ``None``).

    Convenience wrapper around :func:`chunk_segments` for callers that already
    have plain text rather than :class:`TextSegment` objects.
    """
    segment = TextSegment(text=normalize_whitespace(text), page_number=None)
    return chunk_segments([segment], strategy, chunk_size, chunk_overlap)


def embed_chunks(chunks: List["Chunk"]) -> List[List[float]]:
    """Batch-embed a list of :class:`Chunk` objects into 384-dim vectors.

    Thin wrapper around :func:`embed_texts` (which asserts the dimension), kept
    for readability in the ingestion pipeline.

    Args:
        chunks: The chunks to embed.

    Returns:
        A list of vectors aligned with ``chunks`` (empty if ``chunks`` is empty).
    """
    return embed_texts([chunk.text for chunk in chunks])


# -----------------------------------------------------------------------------
# Filename sanitisation
# -----------------------------------------------------------------------------
# Anything not in this safe set is replaced with '_'. Prevents path traversal
# and awkward characters reaching the database / logs.
_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._ -]")


def sanitize_filename(filename: str, max_length: int = 255) -> str:
    """Return a safe, path-free version of a filename.

    Strips any directory components (defends against path traversal such as
    ``../../etc/passwd``), replaces unsafe characters with ``_``, collapses
    whitespace, and truncates to ``max_length``.

    Args:
        filename: The raw (possibly untrusted) filename.
        max_length: Maximum length of the returned name.

    Returns:
        A sanitised filename, or an empty string if nothing usable remains.
    """
    if not filename:
        return ""
    # Take only the last path component, regardless of / or \ separators.
    base = re.split(r"[\\/]", filename)[-1].strip()
    base = _UNSAFE_FILENAME_CHARS.sub("_", base)
    base = re.sub(r"\s+", " ", base).strip("._ ")
    return base[:max_length]

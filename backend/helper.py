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

import io
import logging
import os
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, List, Optional

from dotenv import find_dotenv, load_dotenv

if TYPE_CHECKING:  # import only for type hints; avoids importing torch at runtime
    from sentence_transformers import SentenceTransformer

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

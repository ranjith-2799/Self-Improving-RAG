-- =============================================================================
--  Self-Improving RAG Pipeline
--  Phase 1 - Foundation & Document Ingestion
--  Migration: 001_phase1_schema.sql
--  Purpose  : Create the two core tables of the data layer -> documents, chunks
-- -----------------------------------------------------------------------------
--  Run ONCE, after pgvector is enabled:
--      create extension if not exists vector;   (already done in Phase 0)
--
--  Notes:
--   * Uses "create table if not exists" so the migration is safely re-runnable.
--   * gen_random_uuid() is built into Postgres 13+ (no pgcrypto needed).
--   * Indexes are intentionally NOT here -> see migration 002 (base indexes)
--     and a later migration for the HNSW vector index, which must be built
--     AFTER the first bulk insert for good recall.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- documents : one row per uploaded source document + its ingestion status
-- -----------------------------------------------------------------------------
create table if not exists documents (
    doc_id          uuid primary key default gen_random_uuid(),
    filename        text    not null,                       -- original file name
    corpus          text    not null                        -- which corpus it belongs to
                    check (corpus in ('banking', 'medical', 'technical')),
    file_type       text    not null                        -- source file format
                    check (file_type in ('pdf', 'docx', 'txt', 'csv')),
    file_size_bytes bigint  not null,                        -- raw file size
    chunk_count     integer not null default 0,             -- number of chunks produced
    chunk_strategy  text    not null,                        -- 'fixed' | 'sentence' | 'recursive'
    chunk_size      integer not null,                        -- configured chunk size
    chunk_overlap   integer not null,                        -- configured overlap
    embed_model     text    not null,                        -- e.g. 'all-MiniLM-L6-v2'
    status          text    not null default 'pending'       -- ingestion lifecycle
                    check (status in ('pending', 'indexed', 'failed')),
    error_message   text,                                    -- populated when status = 'failed'
    created_at      timestamptz not null default now()
);

-- -----------------------------------------------------------------------------
-- chunks : one row per chunk, holding the embedding + a keyword-search vector.
--          corpus/filename/page_number are denormalized from the parent doc so
--          Phase 2 metadata filtering (F3) and citation rendering need no join.
-- -----------------------------------------------------------------------------
create table if not exists chunks (
    chunk_id     uuid primary key default gen_random_uuid(),
    doc_id       uuid    not null                            -- parent document
                 references documents(doc_id) on delete cascade,
    chunk_index  integer not null,                           -- 0-based order within the document
    content      text    not null,                           -- the chunk text itself
    char_count   integer not null,                           -- length of content in characters
    page_number  integer,                                    -- nullable; PDFs only
    corpus       text    not null,                           -- denormalized for fast F3 filtering
    filename     text    not null,                           -- denormalized for fast citation render
    embedding    vector(384) not null,                       -- pgvector column (all-MiniLM-L6-v2)
    fts          tsvector generated always as
                 (to_tsvector('english', content)) stored,   -- keyword search (BM25-like)
    created_at   timestamptz not null default now()
);

-- =============================================================================
--  Self-Improving RAG Pipeline
--  Phase 1 - Foundation & Document Ingestion
--  Migration: 002_phase1_indexes.sql
--  Purpose  : Create the BASE (non-vector) indexes on the chunks table.
-- -----------------------------------------------------------------------------
--  Run AFTER migration 001 (tables) has been applied.
--
--  IMPORTANT: The HNSW vector index (chunks.embedding) is deliberately NOT here.
--  It must be built AFTER the first bulk insert of chunks for good recall and
--  faster loading -> see the later migration created in the HNSW task.
--
--  "create index if not exists" makes this migration safely re-runnable.
-- =============================================================================

-- Fast "list all chunks of a document" lookups (and FK join performance).
create index if not exists idx_chunks_doc_id
    on chunks (doc_id);

-- F3 metadata filtering: quickly restrict retrieval to a single corpus.
create index if not exists idx_chunks_corpus
    on chunks (corpus);

-- Keyword search: GIN index over the generated full-text (tsvector) column.
create index if not exists idx_chunks_fts
    on chunks using gin (fts);

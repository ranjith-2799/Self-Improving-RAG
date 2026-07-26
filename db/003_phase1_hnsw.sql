-- =============================================================================
--  Self-Improving RAG Pipeline
--  Phase 1 - Foundation & Document Ingestion
--  Migration: 003_phase1_hnsw.sql
--  Purpose  : Create the HNSW approximate-nearest-neighbour index used for
--             semantic (cosine) similarity search over chunks.embedding.
-- -----------------------------------------------------------------------------
--  Ordering: the plan recommends building this index AFTER the initial bulk
--  insert, for best recall and faster loading on large initial loads. pgvector's
--  HNSW index is incremental, so rows inserted after the index exists are still
--  indexed automatically -- for the ~60-document MVP corpus the build order has
--  negligible impact. For a very large re-ingestion, drop and rebuild this index
--  after loading for optimal build speed.
--
--  vector_cosine_ops -> the '<=>' cosine-distance operator used by retrieval.
--  "create index if not exists" makes this migration safely re-runnable.
-- =============================================================================

create index if not exists idx_chunks_embedding
    on chunks using hnsw (embedding vector_cosine_ops);

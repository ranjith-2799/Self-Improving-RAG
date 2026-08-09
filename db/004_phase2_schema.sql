-- =============================================================================
--  Self-Improving RAG Pipeline
--  Phase 2 - RAG Core Pipeline
--  Migration: 004_phase2_schema.sql
--  Purpose  : Create the two Phase 2 tables ->
--               queries   - one row per user query through the pipeline
--               feedback  - thumbs up/down + comment against a query (F7)
-- -----------------------------------------------------------------------------
--  Run AFTER the Phase 1 migrations (documents/chunks must already exist).
--  "create table/index if not exists" makes this migration safely re-runnable.
--
--  Feature columns:
--    F1 -> rewritten_query          F5 -> retrieval_ms / rerank_ms /
--    F2 -> refused, top_score              generation_ms / total_ms /
--    F3 -> filters (jsonb)                 est_tokens / est_cost_usd
--    F4 -> citations (jsonb)         F8 -> cache_hit
--
--  IMPORTANT: queries.config_id is a plain nullable uuid here. Its FOREIGN KEY
--  to config_registry is intentionally deferred to Phase 5 (that table does not
--  exist yet), matching the plan's ordering.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- queries : one row per user query through the RAG pipeline
-- -----------------------------------------------------------------------------
create table if not exists queries (
    query_id        uuid primary key default gen_random_uuid(),
    question        text    not null,                          -- the raw user question
    rewritten_query text,                                      -- F1: null if rewriting was off
    filters         jsonb,                                     -- F3: {corpus, file_type, date_from...}
    answer          text,                                      -- null when the refusal fallback fired
    refused         boolean not null default false,            -- F2: 'I don't know' fallback fired
    citations       jsonb,                                     -- F4: [{chunk_id, start, end, filename}]
    top_score       real,                                      -- best re-rank score (drives F2)
    retrieval_ms    integer,                                   -- F5: retrieval time
    rerank_ms       integer,                                   -- F5: re-rank time
    generation_ms   integer,                                   -- F5: LLM time
    total_ms        integer,                                   -- F5: end-to-end time
    est_tokens      integer,                                   -- F5: token estimate
    est_cost_usd    numeric(10,6),                             -- F5: estimated cost
    cache_hit       boolean not null default false,            -- F8: answer served from cache
    config_id       uuid,                                      -- FK to config_registry added in Phase 5 (nullable now)
    created_at      timestamptz not null default now()
);

-- -----------------------------------------------------------------------------
-- feedback : one row per user rating of an answer (F7)
-- -----------------------------------------------------------------------------
create table if not exists feedback (
    feedback_id uuid primary key default gen_random_uuid(),
    query_id    uuid    not null                               -- the rated query
                references queries(query_id) on delete cascade,
    rating      text    not null check (rating in ('up', 'down')),
    comment     text,                                          -- optional free-text comment
    created_at  timestamptz not null default now()
);

-- -----------------------------------------------------------------------------
-- Indexes
-- -----------------------------------------------------------------------------
-- Fast "recent queries first" reads for history / dashboards.
create index if not exists idx_queries_created_at
    on queries (created_at desc);

-- Fast "all feedback for a query" lookups.
create index if not exists idx_feedback_query_id
    on feedback (query_id);

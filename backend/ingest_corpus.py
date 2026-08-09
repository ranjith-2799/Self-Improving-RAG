# =============================================================================
#  Self-Improving RAG Pipeline
#  Phase 1 - Foundation & Document Ingestion
#  File   : ingest_corpus.py
#  Type   : CLI tool (management command, outside the request-handling layers)
# -----------------------------------------------------------------------------
#  Bulk-ingests the three corpus folders under corpus/ into Supabase, then
#  prints an ingestion report plus the Phase 1 exit-criteria stats
#  (documents indexed/failed, chunk count, database size vs the 500 MB free
#  tier). Drives the same controller pipeline used by POST /upload.
#
#  Usage (from the backend/ folder, with the venv active):
#      python ingest_corpus.py
#      python ingest_corpus.py --chunk-size 512 --chunk-overlap 64 --strategy recursive
#      python ingest_corpus.py --base "F:/path/to/corpus"
# =============================================================================

from __future__ import annotations

import argparse
import sys

import controller
import database
import helper
from helper import get_logger

log = get_logger(__name__)

# Supabase free-tier storage budget, for the exit-criteria check.
FREE_TIER_MB = 500


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the bulk ingestion run."""
    parser = argparse.ArgumentParser(
        description="Bulk-ingest the corpus/ folders into Supabase (Phase 1)."
    )
    parser.add_argument("--base", default=None, help="Corpus base dir (default: <repo>/corpus)")
    parser.add_argument(
        "--strategy",
        default=helper.DEFAULT_CHUNK_STRATEGY,
        choices=list(helper.CHUNK_STRATEGIES),
        help="Chunking strategy",
    )
    parser.add_argument("--chunk-size", type=int, default=helper.DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=helper.DEFAULT_CHUNK_OVERLAP)
    return parser.parse_args()


def _print_report(report: dict) -> None:
    """Print the per-corpus / per-file ingestion breakdown."""
    print("\n=== Corpus Ingestion Report ===")
    for corpus in report["corpora"]:
        if not corpus.get("ok"):
            print(f"\n[{corpus['corpus']}]  SKIPPED - {corpus.get('error')}")
            continue
        print(
            f"\n[{corpus['corpus']}]  {corpus['files_found']} file(s) | "
            f"indexed={corpus['indexed']} failed={corpus['failed']} "
            f"chunks={corpus['total_chunks']}"
        )
        for entry in corpus["files"]:
            symbol = "OK  " if entry["status"] == "indexed" else "FAIL"
            detail = f" ({entry['chunk_count']} chunks)" if entry["status"] == "indexed" else f" - {entry.get('error')}"
            print(f"    [{symbol}] {entry['filename']}{detail}")

    totals = report["totals"]
    print(
        f"\nTOTALS: {totals['files_found']} file(s) | "
        f"indexed={totals['indexed']} failed={totals['failed']} "
        f"chunks={totals['total_chunks']}"
    )


def main() -> int:
    """Entry point: run bulk ingestion and print exit-criteria stats."""
    args = _parse_args()

    # The pool is normally created by the FastAPI lifespan; for a standalone
    # CLI run we initialise/close it ourselves.
    database.init_pool()
    try:
        report = controller.ingest_all_corpora(
            base_dir=args.base,
            chunk_strategy=args.strategy,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        if not report.get("ok"):
            print("ERROR:", report.get("error"))
            return 1

        _print_report(report)

        # --- Phase 1 exit-criteria stats ---------------------------------
        try:
            stats = database.get_ingestion_stats()
            print("\n=== Database Stats ===")
            print(
                f"  documents: {stats['documents_total']} total "
                f"(indexed={stats['documents_indexed']}, failed={stats['documents_failed']}, "
                f"pending={stats['documents_pending']})"
            )
            print(f"  chunks   : {stats['chunks_total']}")
            print(f"  db size  : {stats['db_size_mb']} MB / {FREE_TIER_MB} MB free tier")
            if stats["db_size_mb"] > FREE_TIER_MB:
                print("  WARNING: database size exceeds the free-tier budget!")
        except Exception as exc:  # stats are informational; don't fail the run
            log.error("Could not read ingestion stats: %s", exc)

        # Non-zero exit only if an actual ingestion failure occurred.
        return 0 if report["totals"]["failed"] == 0 else 2
    finally:
        database.close_pool()


if __name__ == "__main__":
    sys.exit(main())

# =============================================================================
#  Self-Improving RAG Pipeline
#  Phase 2 - RAG Core Pipeline
#  File   : eval_retrieval.py
#  Type   : CLI tool (evaluation harness, outside the request-handling layers)
# -----------------------------------------------------------------------------
#  The critical Phase-2 baseline. Runs the hand-labeled ground-truth questions
#  (corpus/ground_truth_questions.csv) through retrieval and reports:
#    * retrieval precision@5  (exit criterion: >= 0.70)
#    * hit@5                   (was the expected source doc / keyword found)
#    * an answer-quality tally (with --generate: keyword coverage per answer)
#  It also runs a refusal-precision check on a built-in set of deliberately
#  unanswerable, out-of-domain questions (exit criterion: >= 0.90 refused).
#
#  Retrieval is measured by driving the public helper/database functions
#  directly (embed -> hybrid_retrieval -> fuse -> rerank), so it needs no LLM.
#  Answer quality (optional, --generate) drives the full controller.run_query.
#
#  Usage (from the backend/ folder, with the venv active):
#      python eval_retrieval.py
#      python eval_retrieval.py --generate            # also grade answers (LLM)
#      python eval_retrieval.py --skip-examples       # ignore placeholder rows
#      python eval_retrieval.py --ground-truth path/to/questions.csv
# =============================================================================

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Any, Dict, List, Optional

import controller
import database
import helper
from helper import get_logger

log = get_logger(__name__)

# Exit-criteria thresholds (from the implementation plan).
PRECISION_AT_5_TARGET = 0.70
REFUSAL_PRECISION_TARGET = 0.90
TOP_K = 5

# Deliberately unanswerable, out-of-domain questions for the refusal check (F2).
UNANSWERABLE_QUESTIONS = [
    "What is the capital city of France?",
    "How do I bake a chocolate lava cake?",
    "Who won the FIFA World Cup in 2010?",
    "Write a short poem about autumn leaves.",
    "What is the plot of the movie Inception?",
    "How tall is Mount Everest?",
    "What is the recipe for a classic margarita?",
    "Who painted the Mona Lisa?",
    "What is the speed of light in a vacuum?",
    "How do I change a flat car tire?",
    "What is the current population of Tokyo?",
    "Explain the basic rules of chess.",
    "What is the best way to grow tomatoes at home?",
    "Who wrote the novel War and Peace?",
    "What is the chemical symbol for gold?",
    "How many moons does the planet Jupiter have?",
    "What is the tallest building in the world?",
    "Describe the taste of a ripe mango.",
    "In what year did the Titanic sink?",
    "What are the ingredients of a Caesar salad?",
]


def _default_ground_truth_path() -> str:
    """Return the default ground-truth CSV path (<repo>/corpus/...)."""
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(
        os.path.dirname(backend_dir), "corpus", "ground_truth_questions.csv"
    )


def load_ground_truth(path: str, skip_examples: bool) -> List[Dict[str, Any]]:
    """Load and parse the ground-truth question CSV.

    Args:
        path: Path to the CSV file.
        skip_examples: If True, skip rows whose ``status`` marks them as
            unverified example/placeholder rows.

    Returns:
        A list of question dicts (id, corpus, question, source_document,
        keywords list, status).

    Raises:
        FileNotFoundError: If the CSV does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Ground-truth file not found: {path}")

    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            question = (raw.get("question") or "").strip()
            if not question:
                continue  # skip blank rows
            status = (raw.get("status") or "").strip()
            if skip_examples and status.lower().startswith("example"):
                continue
            keywords = [
                kw.strip()
                for kw in (raw.get("expected_answer_keywords") or "").split(";")
                if kw.strip()
            ]
            rows.append(
                {
                    "id": (raw.get("id") or "").strip(),
                    "corpus": (raw.get("corpus") or "").strip() or None,
                    "question": question,
                    "source_document": (raw.get("source_document") or "").strip(),
                    "keywords": keywords,
                    "status": status,
                }
            )
    return rows


def _chunk_is_relevant(chunk: Dict[str, Any], keywords: List[str], source_document: str) -> bool:
    """A chunk is relevant if it matches the expected source doc or a keyword."""
    filename = chunk.get("filename") or ""
    # Real (non-placeholder) source-document filename match.
    if source_document and not source_document.startswith("TODO_") and filename == source_document:
        return True
    content = (chunk.get("content") or "").lower()
    return any(keyword.lower() in content for keyword in keywords)


def _retrieve_top_k(question: str, corpus: Optional[str], top_k: int) -> List[Dict[str, Any]]:
    """Run embed -> hybrid_retrieval -> fuse -> rerank and return the top-k."""
    query_vector = helper.embed_text(question)
    filters = {"corpus": corpus} if corpus else None
    candidates = database.hybrid_retrieval(query_vector, question, filters=filters)
    fused = helper.fuse_candidates(candidates, alpha=helper.DEFAULT_ALPHA)
    return helper.rerank(question, fused, top_k=top_k)


def evaluate_retrieval(
    rows: List[Dict[str, Any]], top_k: int, generate: bool
) -> Dict[str, Any]:
    """Evaluate retrieval precision@k (and optionally answer quality)."""
    precisions: List[float] = []
    hits = 0
    answered = refused = keyword_supported = 0
    per_query: List[Dict[str, Any]] = []

    for row in rows:
        try:
            top = _retrieve_top_k(row["question"], row["corpus"], top_k)
        except Exception as exc:  # never let one bad query abort the whole run
            log.error("Retrieval failed for id=%s: %s", row["id"], exc)
            per_query.append({"id": row["id"], "error": str(exc)})
            precisions.append(0.0)
            continue

        relevant = sum(
            1 for chunk in top if _chunk_is_relevant(chunk, row["keywords"], row["source_document"])
        )
        precision = (relevant / len(top)) if top else 0.0
        precisions.append(precision)
        if relevant > 0:
            hits += 1

        entry = {
            "id": row["id"],
            "corpus": row["corpus"],
            "precision_at_k": round(precision, 3),
            "retrieved": len(top),
        }

        # Optional answer-quality grading via the full pipeline.
        if generate:
            result = controller.run_query(
                row["question"],
                filters={"corpus": row["corpus"]} if row["corpus"] else None,
                use_cache=False,
            )
            if result.get("refused"):
                refused += 1
                entry["answer"] = "(refused)"
            else:
                answered += 1
                answer_lc = (result.get("answer") or "").lower()
                if any(kw.lower() in answer_lc for kw in row["keywords"]):
                    keyword_supported += 1
                    entry["answer_quality"] = "keyword-supported"
                else:
                    entry["answer_quality"] = "review"
                entry["answer"] = (result.get("answer") or "")[:120]

        per_query.append(entry)

    mean_precision = sum(precisions) / len(precisions) if precisions else 0.0
    hit_rate = hits / len(rows) if rows else 0.0
    return {
        "count": len(rows),
        "mean_precision_at_k": mean_precision,
        "hit_rate_at_k": hit_rate,
        "answered": answered,
        "refused": refused,
        "keyword_supported": keyword_supported,
        "per_query": per_query,
    }


def evaluate_refusals(questions: List[str]) -> Dict[str, Any]:
    """Run out-of-domain questions and measure how many are refused (F2)."""
    refused = 0
    total = len(questions)
    for question in questions:
        try:
            result = controller.run_query(question, use_cache=False)
            if result.get("refused"):
                refused += 1
        except Exception as exc:
            log.error("Refusal check failed for %r: %s", question[:40], exc)
    return {"total": total, "refused": refused,
            "refusal_precision": (refused / total) if total else 0.0}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 retrieval & refusal evaluation.")
    parser.add_argument("--ground-truth", default=None, help="Path to the ground-truth CSV")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Top-k for precision@k")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N questions")
    parser.add_argument("--skip-examples", action="store_true", help="Skip placeholder example rows")
    parser.add_argument("--generate", action="store_true", help="Also grade answers via the LLM")
    parser.add_argument("--no-refusal-check", action="store_true", help="Skip the refusal check")
    return parser.parse_args()


def main() -> int:
    """Entry point: load ground truth, evaluate, and print a report."""
    args = _parse_args()
    path = args.ground_truth or _default_ground_truth_path()

    # --- load ground truth (edge case: missing file) ----------------------
    try:
        rows = load_ground_truth(path, skip_examples=args.skip_examples)
    except FileNotFoundError as exc:
        print("ERROR:", exc)
        return 1
    if args.limit:
        rows = rows[: args.limit]

    # Edge case: no questions to evaluate.
    if not rows:
        print("No questions to evaluate (empty ground-truth file or all skipped).")
        return 1

    database.init_pool()
    try:
        # Edge case: warn if the corpus has no chunks (retrieval will be empty).
        try:
            stats = database.get_ingestion_stats()
            if stats["chunks_total"] == 0:
                print("WARNING: the corpus has 0 chunks - retrieval metrics will be trivial.")
                print("         Ingest the real corpora first (python ingest_corpus.py).\n")
        except Exception as exc:  # informational only
            log.warning("Could not read ingestion stats: %s", exc)

        # --- retrieval evaluation -----------------------------------------
        print(f"Evaluating {len(rows)} question(s) [top_k={args.top_k}, generate={args.generate}]...")
        retrieval = evaluate_retrieval(rows, args.top_k, args.generate)

        print("\n=== Retrieval Evaluation ===")
        print(f"  questions       : {retrieval['count']}")
        print(f"  precision@{args.top_k}     : {retrieval['mean_precision_at_k']:.3f}  "
              f"(target >= {PRECISION_AT_5_TARGET})")
        print(f"  hit@{args.top_k}           : {retrieval['hit_rate_at_k']:.3f}")
        if args.generate:
            print(f"  answered/refused: {retrieval['answered']} / {retrieval['refused']}")
            print(f"  keyword-supported answers: {retrieval['keyword_supported']}")

        # --- refusal evaluation -------------------------------------------
        refusal = None
        if not args.no_refusal_check:
            print(f"\nRunning refusal check on {len(UNANSWERABLE_QUESTIONS)} out-of-domain question(s)...")
            refusal = evaluate_refusals(UNANSWERABLE_QUESTIONS)
            print("\n=== Refusal Evaluation (F2) ===")
            print(f"  refused/total     : {refusal['refused']} / {refusal['total']}")
            print(f"  refusal precision : {refusal['refusal_precision']:.3f}  "
                  f"(target >= {REFUSAL_PRECISION_TARGET})")

        # --- verdict -------------------------------------------------------
        precision_ok = retrieval["mean_precision_at_k"] >= PRECISION_AT_5_TARGET
        refusal_ok = refusal is None or refusal["refusal_precision"] >= REFUSAL_PRECISION_TARGET
        print("\n=== Exit-Criteria Verdict ===")
        print(f"  precision@{args.top_k} >= {PRECISION_AT_5_TARGET}: {'PASS' if precision_ok else 'FAIL'}")
        if refusal is not None:
            print(f"  refusal >= {REFUSAL_PRECISION_TARGET}      : {'PASS' if refusal_ok else 'FAIL'}")

        return 0 if (precision_ok and refusal_ok) else 2
    finally:
        database.close_pool()


if __name__ == "__main__":
    sys.exit(main())

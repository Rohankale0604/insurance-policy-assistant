"""Retrieval quality gate for CI: exit with an error if search quality drops below the thresholds.

  python -m eval.gate --min-hit5 0.95 --min-mrr 0.85
Uses no LLM calls. Needs the index (QDRANT_PATH / COLLECTION) and the question files.
"""
import argparse
import sys

from app.config import settings
from app.retrieve import retrieve
from eval.run_eval import first_rank, load_questions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", default=["data/eval/questions.csv", "data/eval/heldout.csv"])
    ap.add_argument("--min-hit5", type=float, default=0.95)
    ap.add_argument("--min-mrr", type=float, default=0.85)
    a = ap.parse_args()

    ranks = []
    for path in a.csv:
        for row in load_questions(path).itertuples():
            if str(row.answerable).lower() != "yes":
                continue
            ranks.append(first_rank(retrieve(row.question, 10), row.gold_doc, row.gold_pages))
    n = len(ranks)
    hit1 = sum(1 for r in ranks if r == 1) / n
    hit5 = sum(1 for r in ranks if r and r <= 5) / n
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"collection={settings.collection} rerank={settings.rerank} pool={settings.rerank_pool}")
    print(f"questions={n} hit@1={hit1:.3f} hit@5={hit5:.3f} mrr={mrr:.3f}")
    print(f"thresholds: hit@5 >= {a.min_hit5}, mrr >= {a.min_mrr}")
    if hit5 < a.min_hit5 or mrr < a.min_mrr:
        sys.exit("QUALITY GATE FAILED")
    print("quality gate passed")


if __name__ == "__main__":
    main()
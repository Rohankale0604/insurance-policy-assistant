"""Compare search settings on both question sets (no LLM calls, uses no Groq quota).

Run:  python bench_retrieval.py
"""
import time

from app.config import settings
from app.retrieve import get_reranker, retrieve
from eval.run_eval import first_rank, load_questions

settings.collection = "policies_sections"
FILES = ["data/eval/questions.csv", "data/eval/heldout.csv"]
rows = []
for f in FILES:
    rows += [r for r in load_questions(f).itertuples() if str(r.answerable).lower() == "yes"]

MINILM = "Xenova/ms-marco-MiniLM-L-6-v2"
CONFIGS = [
    ("dense only", False, 20, MINILM),
    ("rerank MiniLM pool 20", True, 20, MINILM),
    ("rerank MiniLM pool 10", True, 10, MINILM),
    ("rerank jina-tiny pool 10", True, 10, "jinaai/jina-reranker-v1-tiny-en"),
]

print(f"{len(rows)} answerable questions (both sets together)\n")
print(f"{'config':28} {'hit@1':>6} {'hit@5':>6} {'MRR':>6} {'p50 ms':>8} {'p95 ms':>8}")
for name, rr, pool, model in CONFIGS:
    try:
        settings.rerank, settings.rerank_pool, settings.rerank_model = rr, pool, model
        get_reranker.cache_clear()
        retrieve("warm up question about waiting period", 5)  # load the models before timing
        ranks, times = [], []
        for r in rows:
            t = time.perf_counter()
            srcs = retrieve(r.question, 10)
            times.append((time.perf_counter() - t) * 1000)
            ranks.append(first_rank(srcs, r.gold_doc, r.gold_pages))
        n = len(rows)
        h1 = sum(1 for x in ranks if x == 1) / n
        h5 = sum(1 for x in ranks if x and x <= 5) / n
        mrr = sum(1 / x for x in ranks if x) / n
        times.sort()
        print(f"{name:28} {h1:6.3f} {h5:6.3f} {mrr:6.3f} {times[n // 2]:8.0f} {times[int(n * 0.95)]:8.0f}")
    except Exception as e:
        print(f"{name:28} failed: {e}")
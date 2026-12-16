"""Run a labeled question set and print/save metrics.

Two modes:
  retrieval-only (no LLM calls, free, takes seconds):
    python -m eval.run_eval --retrieval-only --tag r_step1 --collection policies_sections
    python -m eval.run_eval --retrieval-only --csv data/eval/heldout.csv --tag r_heldout --collection policies_sections
  full (answers + optional judge; uses Groq requests, free tier is limited per day):
    python -m eval.run_eval --tag step1 --collection policies_sections --judge --sleep 3
    python -m eval.run_eval ... --judge --judge-model openai/gpt-oss-20b   # judge on a different model/quota

CSV columns: id,category,question,answerable,gold_doc,gold_pages,gold_answer
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from app.config import settings
from app.rag import answer, build_context, get_llm

JUDGE_PROMPT = """You are grading a RAG answer about insurance policies.
Question: {q}
Gold answer: {gold}
Model answer: {ans}
Sources given to the model:
{ctx}

Return JSON only: {{"correct": 0 or 1, "faithful": 0 or 1}}
correct = 1 if the model answer states the main fact(s) of the gold answer correctly and does not contradict it.
Leaving out a minor secondary condition is acceptable. If the model answer gives a different number, period,
amount or rule than the gold answer, correct = 0.
faithful = 1 if every factual claim in the model answer is supported by the sources."""


def is_rate_limit(e: Exception) -> bool:
    return type(e).__name__ == "RateLimitError"


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    v = sorted(values)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def first_rank(sources: list[dict], gold_doc: str, gold_pages: str):
    """1-based rank of the first retrieved chunk from the gold document and a gold page, else None."""
    pages = {x.strip() for x in str(gold_pages).split(";") if x.strip()}
    for i, s in enumerate(sources, start=1):
        if s["doc"] != gold_doc:
            continue
        if not pages or str(s["page"]) in pages:
            return i
    return None


def is_hit(sources: list[dict], gold_doc: str, gold_pages: str) -> bool:
    return first_rank(sources, gold_doc, gold_pages) is not None


def load_questions(path: str) -> pd.DataFrame:
    # dtype=str keeps page numbers like "13" as text (otherwise pandas turns a numeric column into 13.0)
    return pd.read_csv(path, dtype=str).fillna("")


def judge(row, res, judge_model: str) -> dict:
    prompt = JUDGE_PROMPT.format(
        q=row.question, gold=row.gold_answer, ans=res["answer"], ctx=build_context(res["sources"])
    )
    try:
        r = get_llm().chat.completions.create(
            model=judge_model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        d = json.loads(r.choices[0].message.content)
        return {"correct": int(d.get("correct", 0)), "faithful": int(d.get("faithful", 0))}
    except Exception as e:
        if is_rate_limit(e):
            raise
        print("  judge failed:", e)
        return {"correct": None, "faithful": None}


def save(tag: str, summary: dict, rows: list) -> None:
    Path("eval/results").mkdir(parents=True, exist_ok=True)
    fn = Path("eval/results") / f"{tag}_{datetime.now():%Y%m%d_%H%M%S}.json"
    fn.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("saved:", fn)


def run_retrieval_only(df: pd.DataFrame, a) -> None:
    from app.retrieve import retrieve

    rows = []
    for row in df.itertuples():
        if str(row.answerable).lower() != "yes":
            continue
        srcs = retrieve(row.question, 10)
        rank = first_rank(srcs, row.gold_doc, row.gold_pages)
        rows.append({
            "id": row.id, "category": row.category, "rank": rank,
            "top5": [(s["doc"], s["page"]) for s in srcs[:5]],
        })
    n = max(1, len(rows))

    def hit_at(k):
        return round(sum(1 for r in rows if r["rank"] is not None and r["rank"] <= k) / n, 3)

    summary = {
        "tag": a.tag, "collection": a.collection, "mode": "retrieval-only", "csv": a.csv,
        "n_answerable": len(rows),
        "hit@1": hit_at(1), "hit@3": hit_at(3), "hit@5": hit_at(5), "hit@10": hit_at(10),
        "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3),
    }
    print("\n=== RETRIEVAL SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print("\nrows where the right page is NOT in the top 5:")
    for r in rows:
        if r["rank"] is None or r["rank"] > 5:
            print(f"  id {r['id']} ({r['category']}): rank={r['rank']}  top5={r['top5']}")
    save(a.tag, summary, rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/eval/questions.csv")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--collection", default=settings.collection)
    ap.add_argument("--retrieval-only", action="store_true", help="no LLM calls: only hit@k and MRR")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--judge-model", default=None, help="model for the judge (default: same as the answer model)")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between questions (free-tier rate limits)")
    ap.add_argument("--k", type=int, default=settings.top_k)
    a = ap.parse_args()

    settings.collection = a.collection
    judge_model = a.judge_model or settings.llm_model
    print(f"collection: {settings.collection}")

    df = load_questions(a.csv)
    if a.retrieval_only:
        run_retrieval_only(df, a)
        return

    rows, lat, ret_ms, llm_ms = [], [], [], []
    stopped = None
    for row in df.itertuples():
        print(f"[{row.id}] {row.question[:70]}")
        try:
            res = answer(row.question, a.k)
            answerable = str(row.answerable).lower() == "yes"
            out = {
                "id": int(row.id) if str(row.id).isdigit() else row.id,
                "category": row.category,
                "answerable": answerable,
                "abstained": res["abstained"],
                "hit": is_hit(res["sources"], row.gold_doc, row.gold_pages) if answerable else None,
                "latency_ms": res["timings_ms"]["total"],
                "retrieval_ms": res["timings_ms"]["retrieval"],
                "llm_ms": res["timings_ms"]["llm"],
                "prompt_tokens": res["tokens"]["prompt"],
                "completion_tokens": res["tokens"]["completion"],
                "answer": res["answer"],
                "sources": [
                    {"doc": s["doc"], "page": s["page"], "section": s.get("section", ""), "score": round(s["score"], 3)}
                    for s in res["sources"]
                ],
            }
            if a.judge and answerable and not res["abstained"] and row.gold_answer:
                out.update(judge(row, res, judge_model))
        except Exception as e:
            if is_rate_limit(e):
                stopped = str(e)[:400]
                print("\nRATE LIMIT reached. Stopping early and saving the rows finished so far.")
                print(stopped)
                break
            raise
        rows.append(out)
        lat.append(out["latency_ms"])
        ret_ms.append(out["retrieval_ms"])
        llm_ms.append(out["llm_ms"])
        time.sleep(a.sleep)

    ans_rows = [r for r in rows if r["answerable"]]
    un_rows = [r for r in rows if not r["answerable"]]
    judged = [r for r in ans_rows if r.get("correct") is not None]
    cost = sum(
        r["prompt_tokens"] * settings.price_in_per_m + r["completion_tokens"] * settings.price_out_per_m
        for r in rows
    ) / 1e6

    summary = {
        "tag": a.tag,
        "collection": a.collection,
        "csv": a.csv,
        "judge_model": judge_model if a.judge else None,
        "rows_completed": f"{len(rows)}/{len(df)}",
        "stopped_early": bool(stopped),
        f"hit@{a.k}": round(sum(bool(r["hit"]) for r in ans_rows) / max(1, len(ans_rows)), 3),
        "false_abstain_rate": round(sum(r["abstained"] for r in ans_rows) / max(1, len(ans_rows)), 3),
        "correct_abstain_rate": round(sum(r["abstained"] for r in un_rows) / max(1, len(un_rows)), 3),
        "correctness_of_answered": round(sum(r["correct"] for r in judged) / len(judged), 3) if judged else None,
        "faithfulness_of_answered": round(sum(r["faithful"] for r in judged) / len(judged), 3) if judged else None,
        "end_to_end_correct_on_answerable": round(
            sum(1 for r in ans_rows if r.get("correct") == 1) / max(1, len(ans_rows)), 3
        ),
        "latency_p50_ms": round(pct(lat, 50), 1),
        "latency_p95_ms": round(pct(lat, 95), 1),
        "retrieval_p50_ms": round(pct(ret_ms, 50), 1),
        "llm_p50_ms": round(pct(llm_ms, 50), 1),
        "cost_per_query_usd": round(cost / max(1, len(rows)), 6),
    }
    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    save(a.tag, summary, rows)


if __name__ == "__main__":
    main()
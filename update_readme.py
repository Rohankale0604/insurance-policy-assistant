"""Fill the frozen-set results into README.md (run once):  python update_readme.py"""
from pathlib import Path

p = Path("README.md")
s = p.read_text(encoding="utf-8")
done, missed = [], []


def swap(old: str, new: str, label: str) -> None:
    global s
    if old in s:
        s = s.replace(old, new, 1)
        done.append(label)
    else:
        missed.append(label)


swap(
    "| **Frozen final set: baseline** | final | [X] / 19 | [X] / 5 |",
    "| **Frozen final set: baseline** | final | 14 / 19 (74%) * | 4 / 5 |",
    "baseline row",
)
swap(
    "| **Frozen final set: current system** | final | [X] / 19 | [X] / 5 |",
    "| **Frozen final set: current system** | final | 18 / 19 (95%) | 5 / 5 |",
    "current-system row",
)

FROZEN = """### Frozen final set (written once, not tuned on)
24 questions (19 answerable, 5 unanswerable), run once at the end. Page-level search quality:

| System | hit@1 | hit@5 | MRR |
|---|---|---|---|
| Fixed-size chunks, vector search | 0.368 | 0.789 | 0.538 |
| Current: clause-aware v3 chunks + reranker (pool 20) | 0.737 | 0.895 | 0.798 |

Median question time for the current system on this run: 2.1 s (search 1.4 s, LLM 0.7 s), p95 2.8 s, about $0.00026 per question at list price.
\\* One baseline answer could not be graded because the judge model returned malformed JSON; it is counted as not correct, so the baseline is 14 to 15 of 19. The baseline's LLM step took about 7 s in its run against 0.7 s for the current system, which I could not explain (token use was similar), so I do not claim a latency improvement from it.

"""
swap("### End-to-end answers (LLM-judged)", FROZEN + "### End-to-end answers (LLM-judged)", "frozen-set section")

NEW_ITEMS = """6. **Misses on the frozen set.** (a) "Is inpatient dental treatment covered?": the answer is one short item inside a larger chunk, and neither vector search nor the reranker surfaced it, so the assistant wrongly said it did not know. Planned fix: hybrid keyword + vector search. (b) "Within how many hours is the final discharge authorization processed?" counts as a page-level miss because the top result was the IRDAI circular, which states the same three-hour rule, while the answer key pointed to the policy page. The answer was correct, which shows a limit of page-level metrics.

"""
swap("## How it works", NEW_ITEMS + "## How it works", "new failure items")
p.write_text(s, encoding="utf-8")
print("applied:", done)
print("NOT applied (edit README by hand):", missed)
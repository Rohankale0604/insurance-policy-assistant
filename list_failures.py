"""Print the summary and the failing rows of a saved run:  python list_failures.py f_full_final"""
import glob
import json
import sys

tag = sys.argv[1]
d = json.load(open(sorted(glob.glob(f"eval/results/{tag}_*.json"))[-1]))
rows = d["rows"]
print(d["summary"])

ans = [r for r in rows if r["answerable"]]
un = [r for r in rows if not r["answerable"]]
if ans and "correct" in str(rows):
    ok = sum(1 for r in ans if r.get("correct") == 1)
    print(f"\nREADME cells -> answerable correct: {ok} / {len(ans)} | unanswerable refused: "
          f"{sum(1 for r in un if r['abstained'])} / {len(un)}")

print("\nfailing rows:")
for r in rows:
    if "answer" not in r:
        continue
    bad = (r["answerable"] and (r["abstained"] or r.get("correct") == 0 or not r.get("hit"))) or (
        not r["answerable"] and not r["abstained"]
    )
    if bad:
        print(r["id"], r["category"], "hit=", r["hit"], "abstained=", r["abstained"], "correct=", r.get("correct"),
              "|", r["answer"][:160].replace("\n", " "))
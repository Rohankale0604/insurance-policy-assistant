"""Estimate whether the app fits a 512 MB / 0.1 CPU host (Render free tier).

Run from the project folder:  python measure_memory.py
Needs the embedded index:
  $env:QDRANT_PATH="qdrant_local"; python -m app.ingest --chunker sections --collection policies_v3
"""
import os
import time

os.environ["QDRANT_PATH"] = "qdrant_local"

import psutil

proc = psutil.Process()


def mb() -> int:
    return round(proc.memory_info().rss / 1e6)


print(f"python started:            {mb():4d} MB")
from app.config import settings

settings.collection = "policies_v3"
settings.rerank = True
from app.retrieve import get_client, get_embedder, get_reranker, retrieve

print(f"after importing the app:   {mb():4d} MB")
get_client()
print(f"after opening the index:   {mb():4d} MB")
get_embedder()
print(f"after loading embedder:    {mb():4d} MB")
get_reranker()
print(f"after loading reranker:    {mb():4d} MB")

QUESTIONS = [
    "Under ReAssure 2.0, what is the waiting period for pre-existing diseases?",
    "Under my:Optima Secure, are maternity expenses covered?",
    "Under ReAssure 2.0, how many days is the free-look period?",
    "Under ReAssure 2.0, what is the grace period for renewing an annual policy?",
    "According to the IRDAI Master Circular on Health Insurance Business, how quickly must an insurer decide on a cashless authorization request?",
]
retrieve(QUESTIONS[0], 5)  # warm up
peak = mb()

try:
    proc.cpu_affinity([proc.cpu_affinity()[0]])  # pretend to have ONE core only
    print("\n(limited to one CPU core)")
except Exception:
    print("\n(could not limit CPU cores; timings are optimistic)")


def timed(label, rerank, pool):
    settings.rerank, settings.rerank_pool = rerank, pool
    times = []
    for q in QUESTIONS * 2:
        t = time.perf_counter()
        retrieve(q, 5)
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    med = times[len(times) // 2]
    print(f"{label:18s} median {med:6.0f} ms on one core -> roughly {med * 10 / 1000:5.1f} s at 0.1 CPU (memory {mb()} MB)")


timed("dense only", False, 5)
timed("rerank, pool 20", True, 20)
timed("rerank, pool 10", True, 10)
print(f"\npeak memory seen: {max(peak, mb())} MB   (Render free limit: 512 MB)")
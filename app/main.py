import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import settings
from .rag import answer
from .retrieve import retrieve
from .serving import RateLimiter, TTLCache, answer_with_fallback, normalize

app = FastAPI(title="Insurance Policy Assistant")

cache = TTLCache(max_items=200, ttl=3600)
limiter = RateLimiter(per_minute=15)
stats = {"requests": 0, "cache_hits": 0, "degraded": 0, "rate_limited": 0}


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)


class Source(BaseModel):
    doc: str
    page: int
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    sources: list[Source]
    timings_ms: dict[str, float]
    tokens: dict[str, int]
    cached: bool = False
    degraded: bool = False


def to_response(r: dict, degraded: bool, cached: bool = False) -> AskResponse:
    return AskResponse(
        answer=r["answer"],
        abstained=r["abstained"],
        sources=[
            Source(doc=s["doc"], page=s["page"], score=s["score"], snippet=s["text"][:300])
            for s in r["sources"]
        ],
        timings_ms=r["timings_ms"],
        tokens=r["tokens"],
        cached=cached,
        degraded=degraded,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/stats")
def get_stats() -> dict:
    return {
        **stats,
        "cache_items": len(cache),
        "collection": settings.collection,
        "rerank": settings.rerank,
        "rerank_pool": settings.rerank_pool,
        "llm_model": settings.llm_model,
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request) -> AskResponse:
    client = request.client.host if request.client else "unknown"
    if not limiter.allow(client):
        stats["rate_limited"] += 1
        raise HTTPException(status_code=429, detail="Too many questions. Please wait a minute and try again.")
    stats["requests"] += 1

    key = f"{req.top_k}|{normalize(req.question)}"
    t0 = time.perf_counter()
    hit = cache.get(key)
    if hit is not None:
        stats["cache_hits"] += 1
        ms = round((time.perf_counter() - t0) * 1000, 1)
        hit = {**hit, "timings_ms": {"retrieval": 0.0, "llm": 0.0, "total": ms}, "tokens": {"prompt": 0, "completion": 0}}
        return to_response(hit, degraded=False, cached=True)

    try:
        result, degraded = answer_with_fallback(req.question, req.top_k, answer, retrieve)
    except Exception as e:  # search itself failed (for example Qdrant is down)
        raise HTTPException(status_code=503, detail=f"Search is unavailable: {type(e).__name__}")
    if degraded:
        stats["degraded"] += 1
    else:
        cache.set(key, result)
    return to_response(result, degraded=degraded)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Insurance Policy Assistant</title>
<style>
 body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:780px;margin:2rem auto;padding:0 1rem;color:#1d2433}
 textarea{width:100%;box-sizing:border-box;padding:.6rem;font-size:1rem}
 button{margin-top:.5rem;padding:.55rem 1.2rem;font-size:1rem;cursor:pointer}
 .answer{margin-top:1.2rem;padding:1rem;border:1px solid #d5d9e0;border-radius:8px;white-space:pre-wrap}
 .meta{color:#5b6475;font-size:.85rem;margin-top:.5rem}
 .src{margin-top:.6rem;font-size:.9rem;color:#33405a}
 .warn{background:#fff6e0;border-color:#f0c36d}
 small{color:#5b6475}
</style></head><body>
<h1>Insurance Policy Assistant</h1>
<p>Ask about the <b>Niva Bupa ReAssure 2.0</b> and <b>HDFC ERGO my:Optima Secure</b> policy wordings or the
<b>IRDAI Master Circular on Health Insurance Business</b>. Answers come only from these documents and cite the passages used.</p>
<textarea id="q" rows="3" placeholder="e.g. What is the waiting period for pre-existing diseases under ReAssure 2.0?"></textarea>
<button id="go">Ask</button>
<div id="out"></div>
<p><small>Portfolio demo, not insurance advice. Always check the official policy document.</small></p>
<script>
const out = document.getElementById('out');
function el(tag, cls, text){ const e=document.createElement(tag); if(cls) e.className=cls; if(text!==undefined) e.textContent=text; return e; }
document.getElementById('go').onclick = async () => {
  const q = document.getElementById('q').value.trim();
  if (q.length < 3) return;
  out.replaceChildren(el('p', '', 'Searching the documents...'));
  try {
    const r = await fetch('/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question:q, top_k:5})});
    const d = await r.json();
    if (!r.ok) { out.replaceChildren(el('div','answer warn', d.detail || 'Something went wrong.')); return; }
    const box = el('div', 'answer' + (d.degraded ? ' warn' : ''), d.answer);
    const meta = el('div', 'meta', 'Time: ' + Math.round(d.timings_ms.total) + ' ms' + (d.cached ? ' (cached)' : '') + (d.degraded ? ' (search-only mode)' : ''));
    const wrap = el('div');
    wrap.append(box, meta);
    d.sources.forEach((s, i) => wrap.append(el('div', 'src', '[' + (i+1) + '] ' + s.doc + ', page ' + s.page + ': ' + s.snippet + '...')));
    out.replaceChildren(wrap);
  } catch (e) { out.replaceChildren(el('div','answer warn','Could not reach the service.')); }
};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return PAGE
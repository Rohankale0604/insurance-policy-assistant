from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .rag import answer

app = FastAPI(title="Insurance Policy Assistant")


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


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    try:
        r = answer(req.question, req.top_k)
    except Exception as e:  # Week 2: retries, timeouts, fallback model, typed errors
        raise HTTPException(status_code=502, detail=f"Upstream error: {e}")
    return AskResponse(
        answer=r["answer"],
        abstained=r["abstained"],
        sources=[
            Source(doc=s["doc"], page=s["page"], score=s["score"], snippet=s["text"][:300])
            for s in r["sources"]
        ],
        timings_ms=r["timings_ms"],
        tokens=r["tokens"],
    )

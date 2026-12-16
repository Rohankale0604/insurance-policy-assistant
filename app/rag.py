import time
from functools import lru_cache

from groq import Groq

from .config import settings
from .retrieve import retrieve

ABSTAIN = "I don't know based on the provided policy documents."

SYSTEM_PROMPT = f"""You answer questions about health insurance policies using ONLY the numbered sources provided.
Rules:
- Cite sources like [1], [2] after each claim.
- If the sources do not contain the answer, reply exactly: {ABSTAIN}
- Do not use outside knowledge. Do not guess numbers, periods or limits.
- Be concise."""


@lru_cache
def get_llm() -> Groq:
    return Groq(api_key=settings.groq_api_key)


def build_context(sources: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] ({s['doc']}, page {s['page']})\n{s['text']}" for i, s in enumerate(sources, 1)
    )


def is_abstain(text: str) -> bool:
    t = text.lower().replace("\u2019", "'")
    return ABSTAIN.lower() in t or t.startswith("i don't know")


def answer(question: str, top_k: int | None = None) -> dict:
    k = top_k or settings.top_k
    t0 = time.perf_counter()
    sources = retrieve(question, k)
    t1 = time.perf_counter()
    resp = get_llm().chat.completions.create(
        model=settings.llm_model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Sources:\n{build_context(sources)}\n\nQuestion: {question}",
            },
        ],
    )
    t2 = time.perf_counter()
    text = resp.choices[0].message.content.strip()
    return {
        "answer": text,
        "abstained": is_abstain(text),
        "sources": sources,
        "timings_ms": {
            "retrieval": round((t1 - t0) * 1000, 1),
            "llm": round((t2 - t1) * 1000, 1),
            "total": round((t2 - t0) * 1000, 1),
        },
        "tokens": {
            "prompt": resp.usage.prompt_tokens,
            "completion": resp.usage.completion_tokens,
        },
    }

import time
from functools import lru_cache

from groq import Groq

from .config import DOC_TITLES, settings
from .retrieve import retrieve

ABSTAIN = "I don't know based on the provided policy documents."

PROMPT_V1 = f"""You answer questions about health insurance policies using ONLY the numbered sources provided.
Rules:
- Cite sources like [1], [2] after each claim.
- If the sources do not contain the answer, reply exactly: {ABSTAIN}
- Do not use outside knowledge. Do not guess numbers, periods or limits.
- Be concise."""

PROMPT_V2 = f"""You answer questions about health insurance policies using ONLY the numbered sources provided.
The sources come from exactly these documents:
{chr(10).join('- ' + t for t in DOC_TITLES.values())}

Rules:
- Cite sources like [1], [2] after each claim.
- Answer exactly what the question asks. Several clauses can look alike (for example the 30-day initial waiting period, the specified-disease waiting period and the pre-existing disease waiting period): use the clause whose title matches the question.
- If the question is about an insurer, product or document that is not in the list above, reply exactly: {ABSTAIN}
- If the sources do not contain the answer, reply exactly: {ABSTAIN}
- Do not use outside knowledge. Do not guess numbers, periods or limits.
- Be concise."""

SYSTEM_PROMPT = PROMPT_V1  # kept for older imports


def get_system_prompt() -> str:
    return PROMPT_V2 if settings.prompt_version == "v2" else PROMPT_V1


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
    extra = {"reasoning_effort": settings.reasoning_effort} if settings.reasoning_effort else None
    resp = get_llm().chat.completions.create(
        model=settings.llm_model,
        temperature=0,
        messages=[
            {"role": "system", "content": get_system_prompt()},
            {
                "role": "user",
                "content": f"Sources:\n{build_context(sources)}\n\nQuestion: {question}",
            },
        ],
        **({"extra_body": extra} if extra else {}),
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
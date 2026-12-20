import time

import pytest

from app.serving import FALLBACK_TEXT, RateLimiter, TTLCache, answer_with_fallback, normalize


def test_normalize():
    assert normalize("  What IS   the grace period? ") == "what is the grace period?"


def test_cache_expiry_and_eviction():
    c = TTLCache(max_items=2, ttl=0.1)
    c.set("a", 1)
    assert c.get("a") == 1
    time.sleep(0.15)
    assert c.get("a") is None
    c = TTLCache(max_items=2, ttl=60)
    c.set("a", 1)
    c.set("b", 2)
    c.set("c", 3)
    assert c.get("a") is None and c.get("c") == 3 and len(c) == 2


def test_rate_limiter():
    rl = RateLimiter(per_minute=3)
    assert [rl.allow("x", now=t) for t in (0, 1, 2, 3)] == [True, True, True, False]
    assert rl.allow("y", now=3) is True
    assert rl.allow("x", now=61) is True


def test_fallback_returns_sources_when_llm_fails():
    def bad(q, k):
        raise RuntimeError("429")

    def retrieve(q, k):
        return [{"doc": "d.pdf", "page": 3, "text": "t", "score": 0.9}]

    result, degraded = answer_with_fallback("q", 5, bad, retrieve)
    assert degraded and result["answer"] == FALLBACK_TEXT and result["sources"][0]["page"] == 3


def test_search_failure_is_not_hidden():
    def bad(q, k):
        raise RuntimeError("llm")

    def retrieve(q, k):
        raise ConnectionError("qdrant")

    with pytest.raises(ConnectionError):
        answer_with_fallback("q", 5, bad, retrieve)
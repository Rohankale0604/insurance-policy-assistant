"""Small, framework-free helpers for the API: cache, rate limiter and graceful fallback."""
import threading
import time
from collections import OrderedDict, defaultdict, deque

FALLBACK_TEXT = (
    "The answer service is busy or unavailable right now, so here are the most relevant "
    "passages from the documents instead. Please read them directly or try again later."
)


def normalize(question: str) -> str:
    return " ".join(question.lower().split())


class TTLCache:
    """Least-recently-used cache whose entries expire after `ttl` seconds."""

    def __init__(self, max_items: int = 200, ttl: float = 3600.0):
        self.max_items, self.ttl = max_items, ttl
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            stored_at, value = item
            if time.time() - stored_at > self.ttl:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key, value) -> None:
        with self._lock:
            self._data[key] = (time.time(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


class RateLimiter:
    """Allow at most `per_minute` requests per client in any 60-second window."""

    def __init__(self, per_minute: int = 15):
        self.per_minute = per_minute
        self._hits: dict = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, who: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            q = self._hits[who]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True


def answer_with_fallback(question: str, top_k: int, answer_fn, retrieve_fn):
    """Try the full answer. If the LLM step fails (quota, network, bad key), return the retrieved
    passages instead of an error. Returns (result_dict, degraded)."""
    try:
        return answer_fn(question, top_k), False
    except Exception as e:  # noqa: BLE001  (any LLM-side failure should degrade gracefully)
        t0 = time.perf_counter()
        sources = retrieve_fn(question, top_k)  # if search also fails, let the error propagate
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "answer": FALLBACK_TEXT,
            "abstained": False,
            "sources": sources,
            "timings_ms": {"retrieval": ms, "llm": 0.0, "total": ms},
            "tokens": {"prompt": 0, "completion": 0},
            "error": type(e).__name__,
        }, True
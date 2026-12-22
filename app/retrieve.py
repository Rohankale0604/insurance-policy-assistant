import os
from functools import lru_cache

from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from .config import settings


def _threads():
    """Optional cap on ONNX threads (ONNX_THREADS=1 helps on hosts with a fraction of a CPU)."""
    v = os.getenv("ONNX_THREADS", "")
    return int(v) if v.isdigit() and int(v) > 0 else None


@lru_cache
def get_embedder() -> TextEmbedding:
    t = _threads()
    if t:
        return TextEmbedding(model_name=settings.embed_model, threads=t)
    return TextEmbedding(model_name=settings.embed_model)


def make_client() -> QdrantClient:
    """Embedded Qdrant (a folder on disk, no server) if QDRANT_PATH is set, otherwise the Docker server."""
    path = os.getenv("QDRANT_PATH", "")
    if path:
        return QdrantClient(path=path)
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=120)


@lru_cache
def get_client() -> QdrantClient:
    return make_client()


@lru_cache
def get_reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    t = _threads()
    if t:
        return TextCrossEncoder(model_name=settings.rerank_model, threads=t)
    return TextCrossEncoder(model_name=settings.rerank_model)


def retrieve(question: str, k: int) -> list[dict]:
    """Dense vector search; if settings.rerank is on, a cross-encoder reorders a larger candidate pool."""
    pool = max(k, settings.rerank_pool) if settings.rerank else k
    vec = next(iter(get_embedder().embed([question]))).tolist()
    res = get_client().query_points(
        collection_name=settings.collection, query=vec, limit=pool, with_payload=True
    )
    hits = [
        {
            "doc": p.payload["doc"],
            "page": p.payload["page"],
            "section": p.payload.get("section", ""),
            "text": p.payload["text"],
            "score": float(p.score),
        }
        for p in res.points
    ]
    if settings.rerank and len(hits) > 1:
        scores = list(get_reranker().rerank(question, [h["text"] for h in hits]))
        for h, s in zip(hits, scores):
            h["dense_score"] = h["score"]
            h["score"] = float(s)
        hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:k]
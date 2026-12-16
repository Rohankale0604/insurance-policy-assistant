"""Ingestion: PDF -> chunks -> embeddings -> Qdrant.

  python -m app.ingest                                                   # baseline: fixed-size chunks
  python -m app.ingest --chunker sections --collection policies_sections # step 1: clause-aware chunks

Each run writes into its own collection, so the baseline index stays untouched for comparisons.
"""
import argparse
import sys
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # older PyMuPDF
    import fitz

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .chunking import section_chunks
from .config import DOC_TITLES, settings


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Baseline chunker (unchanged): fixed-size windows with overlap."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if len(c) > 50]


def fixed_chunks(doc) -> list[dict]:
    out = []
    for page_no, page in enumerate(doc, start=1):
        text = " ".join(page.get_text("text").split())
        if text:
            for piece in chunk_text(text, settings.chunk_chars, settings.chunk_overlap):
                out.append({"page": page_no, "section": "", "text": piece})
    return out


def sectioned_chunks(doc, title: str) -> list[dict]:
    pages = [(i, page.get_text("text").splitlines()) for i, page in enumerate(doc, start=1)]
    return section_chunks(title, pages)


def build_records(pdfs: list[Path], chunker: str) -> list[dict]:
    records = []
    for pdf in pdfs:
        doc = fitz.open(pdf)
        title = DOC_TITLES.get(pdf.name, pdf.stem)
        chunks = fixed_chunks(doc) if chunker == "fixed" else sectioned_chunks(doc, title)
        for j, c in enumerate(chunks):
            records.append({"doc": pdf.name, "chunk": j, **c})
        print(f"{pdf.name}: {len(chunks)} chunks")
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunker", choices=["fixed", "sections"], default="fixed")
    ap.add_argument("--collection", default=settings.collection)
    a = ap.parse_args()

    pdfs = sorted(Path(settings.raw_dir).glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in {settings.raw_dir}. Add policy PDFs first.")

    records = build_records(pdfs, a.chunker)
    print(f"Embedding {len(records)} chunks with {settings.embed_model} ...")
    embedder = TextEmbedding(model_name=settings.embed_model)
    vectors = [v.tolist() for v in embedder.embed([r["text"] for r in records])]

    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=120)
    if client.collection_exists(a.collection):
        client.delete_collection(a.collection)
    client.create_collection(
        collection_name=a.collection,
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
    )
    points = [
        PointStruct(
            id=i,
            vector=vectors[i],
            payload={k: r[k] for k in ("doc", "page", "chunk", "section", "text")},
        )
        for i, r in enumerate(records)
    ]
    for i in range(0, len(points), 256):
        client.upsert(collection_name=a.collection, points=points[i : i + 256])
    print(f"Done. {len(points)} points in '{a.collection}' (chunker: {a.chunker}).")


if __name__ == "__main__":
    main()

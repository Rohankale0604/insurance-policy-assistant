FROM python:3.12-slim

RUN useradd -m -u 1000 user && mkdir -p /home/user/app && chown user:user /home/user/app
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/home/user/app/.cache/fastembed \
    QDRANT_PATH=/home/user/app/qdrant_data \
    COLLECTION=policies_v3 \
    LLM_MODEL=openai/gpt-oss-120b \
    RERANK=true \
    RERANK_POOL=20

WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

COPY --chown=user app ./app
COPY --chown=user docs_manifest.json .

# Build the search index while the image is built: download the PDFs, chunk, embed, store in
# embedded Qdrant, and pre-load both models so the first request is fast. The PDFs are then deleted.
RUN python -m app.fetch_docs --out data/raw \
 && python -m app.ingest --chunker sections --collection policies_v3 \
 && python -c "from app.retrieve import get_embedder, get_reranker; get_embedder(); get_reranker()" \
 && rm -rf data/raw

EXPOSE 7860
# Hosts such as Render tell the container which port to use through $PORT
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
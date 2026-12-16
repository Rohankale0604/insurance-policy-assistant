# Insurance Policy Assistant

RAG service over public health-insurance policy wordings and regulator circulars. Answers with citations and abstains when the documents do not support an answer. Built to be **measured**: labeled eval set, latency and cost tracking, CI eval gate, deployed demo.

## Results (fill from your own runs)
| Version | hit@5 | correctness | faithfulness | p50 ms | p95 ms | $/query |
|---|---|---|---|---|---|---|
| Baseline (dense only) | [X] | [X] | [X] | [X] | [X] | [X] |
| + hybrid search | | | | | | |
| + reranker | | | | | | |
| + cache | | | | | | |

## Quick start
1. `cp .env.example .env` and add a free Groq API key
2. `docker compose up -d` (Qdrant)
3. `pip install -r requirements.txt`
4. Put policy PDFs in `data/raw/` (not committed; see sources below)
5. `python -m app.ingest`
6. `uvicorn app.main:app --reload`  then open http://localhost:8000/docs
7. `python -m eval.run_eval --tag baseline --judge`

## Sources
[List each document and link to the insurer / IRDAI page]

## Design decisions / failure analysis / limitations
[Write after Week 2]

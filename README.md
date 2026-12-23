# Insurance Policy Assistant

![CI](https://github.com/Rohankale0604/insurance-policy-assistant/actions/workflows/ci.yml/badge.svg)

A retrieval-augmented question-answering service over Indian health-insurance documents (Niva Bupa ReAssure 2.0, HDFC ERGO my:Optima Secure, and the IRDAI Master Circular on Health Insurance Business). It answers with citations to the source pages and declines when the documents do not contain the answer. The project's focus is **measurement**: every change was tested against source-verified question sets.

**Live demo:** _add the Render link here_ (free tier: the first request after idle can take about a minute) | **Demo video:** _add link_

## Results

All answer keys were written from the source PDFs and checked page by page. Sets: `questions.csv` (22 answerable + 4 unanswerable, used while tuning), `heldout.csv` (19 + 4, used to find two further failures, so no longer blind) and `final_test.csv` (19 + 5, frozen, run once at the end).

### Search quality (does the right page reach the LLM?)
Page-level hit@5 / MRR, no LLM involved.

| System | Tuning set (22 q) | Held-out set (19 q) |
|---|---|---|
| Fixed-size chunks, vector search | 0.818 / 0.675 | 0.842 / 0.646 |
| Clause-aware chunks | 0.909 / 0.770 | 0.842 / 0.783 |
| + cross-encoder reranker (pool 10) | 1.000 / 0.955 | 1.000 / 0.904 |
| + parent-heading labels (v3), pool 20 (**current**) | 1.000 / 0.977 | 1.000 / 0.904 |

With a pool of 10, the v3 index missed one held-out question (hit@5 0.947), so the default pool is 20.

### Frozen final set (written once, not tuned on)
24 questions (19 answerable, 5 unanswerable), run once at the end. Page-level search quality:

| System | hit@1 | hit@5 | MRR |
|---|---|---|---|
| Fixed-size chunks, vector search | 0.368 | 0.789 | 0.538 |
| Current: clause-aware v3 chunks + reranker (pool 20) | 0.737 | 0.895 | 0.798 |

Median question time for the current system on this run: 2.1 s (search 1.4 s, LLM 0.7 s), p95 2.8 s, about $0.00026 per question at list price.
\* One baseline answer could not be graded because the judge model returned malformed JSON; it is counted as not correct, so the baseline is 14 to 15 of 19. The baseline's LLM step took about 7 s in its run against 0.7 s for the current system, which I could not explain (token use was similar), so I do not claim a latency improvement from it.

### End-to-end answers (LLM-judged)
| System | Set | Correct answers | Unanswerable refused |
|---|---|---|---|
| Fixed chunks, vector search | tuning | 15 / 22 (68%) | 3 / 4 |
| Clause-aware chunks | tuning | 19 / 22 (86%) | 4 / 4 |
| Fixed chunks, vector search | held-out | 15 / 19 (79%) | 3 / 4 |
| v3 chunks + reranker | held-out | 18 / 19 (95%) | 4 / 4 |
| **Frozen final set: baseline** | final | 14 / 19 (74%) * | 4 / 5 |
| **Frozen final set: current system** | final | 18 / 19 (95%) | 5 / 5 |

Caveats: the judge model differed between rows (gpt-oss-120b for the first three, gpt-oss-20b for the fourth), and the held-out v3 run mixed a pool of 10 (first 17 questions) and 20 (last 6). The frozen-set rows use one judge for both systems. Sets are small, so one question moves a score by about 5 points.

Latency and cost: with a pool of 10, a median question takes about 1.6 s (search 0.7 s, LLM 0.9 s); with a pool of 20, about 3.0 s. List-price cost is about $0.00027 per question (the free tier was used, so actual cost was $0).

## What went wrong, and how it was fixed
1. **Heading separated from its text.** The fixed-size chunker cut the "Pre-existing Diseases (Code-Excl01)" heading away from the "36 months" sentence, so a natural-language question missed it. Fix: clause-aware chunks that keep each heading with its body.
2. **An exclusion read as a benefit.** For "are maternity expenses covered?" the model answered "yes": the chunk never said it sat under "Standard Exclusions". Fix: labels that carry the full parent chain (section > clause > sub-clause).
3. **Detached headings in two-column PDFs.** A clause number and its title arrived far apart in the text stream, burying the withdrawal clause in an unrelated chunk. Fix: bare-title detection.
4. **Wrong clause.** The model answered a "30-day initial wait" question with the 24-month specified-disease wait. Reranking and cleaner chunks reduced this; prompt v2 (clause-matching rule) is implemented but not enabled because it showed no measured gain.
5. **Evaluation bugs.** Page numbers read as floats (hit@5 showed 0.0), an over-strict judge, and a free-tier daily request cap. Fixes: text-typed CSV reading, a judge prompt that tolerates omitted minor conditions, and a retrieval-only mode that needs no LLM calls.

6. **Misses on the frozen set.** (a) "Is inpatient dental treatment covered?": the answer is one short item inside a larger chunk, and neither vector search nor the reranker surfaced it, so the assistant wrongly said it did not know. Planned fix: hybrid keyword + vector search. (b) "Within how many hours is the final discharge authorization processed?" counts as a page-level miss because the top result was the IRDAI circular, which states the same three-hour rule, while the answer key pointed to the policy page. The answer was correct, which shows a limit of page-level metrics.

## How it works
```
PDF (downloaded by hash-checked manifest)
  -> clause-aware chunks with document + section labels
  -> bge-small embeddings -> Qdrant (embedded or server)
question -> embed -> top 20 candidates -> MiniLM cross-encoder rerank -> top 5
  -> LLM (Groq gpt-oss-120b) answers only from the sources, cites [n], or abstains
```
Reliability: 1-hour answer cache, 15 requests per minute per client, a search-only fallback when the LLM is unavailable, `/health` and `/stats` endpoints, pinned dependencies.

CI (GitHub Actions): unit tests, a retrieval quality gate (fails if hit@5 < 0.95 or MRR < 0.85 on the two question sets), and a Docker build with a container smoke test that runs with a deliberately invalid LLM key to prove the fallback.

## Run it yourself
```bash
cp .env.example .env            # add your GROQ_API_KEY
python -m pip install -r requirements.txt
python -m app.fetch_docs --out data/raw      # downloads the PDFs (not stored in this repo)
docker compose up -d                          # Qdrant
python -m app.ingest --chunker sections --collection policies_v3
uvicorn app.main:app                          # open http://127.0.0.1:8000
```
Or with Docker only: `docker build -t policy-assistant .` then `docker run -p 7860:7860 -e GROQ_API_KEY=... policy-assistant`.

Evaluation: `python -m eval.run_eval --retrieval-only --collection policies_v3` (free, no LLM) or add `--judge` for end-to-end scoring. Quality gate: `python -m eval.gate`.

## Limitations
Two small document sets and about 20 questions per set; page-level (not chunk-level) retrieval metrics; the LLM judge is a model from the same family as the answerer; two source PDFs are third-party copies (hashes recorded in `docs_manifest.json`); not insurance advice.

## Sources
Policy wordings and the IRDAI circular are public documents. They are not stored in this repository; `docs_manifest.json` lists the download links and SHA-256 hashes.
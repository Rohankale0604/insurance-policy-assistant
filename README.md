---
title: Insurance Policy Assistant
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Insurance Policy Assistant

Question answering over Indian health-insurance policy documents (Niva Bupa ReAssure 2.0, HDFC ERGO my:Optima Secure) and the IRDAI Master Circular on Health Insurance Business. Answers cite the source passages and the assistant refuses questions the documents cannot answer.

Stack: Python, FastAPI, Qdrant (embedded), fastembed (bge-small embeddings, MiniLM cross-encoder reranker), Groq (gpt-oss-120b), Docker.

Evaluation results, design notes and failure analysis: coming soon.

The source PDFs are not stored in this repository. `docs_manifest.json` lists where they are downloaded from and their SHA-256 hashes.
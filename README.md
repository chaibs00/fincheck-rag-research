# FinCheck RAG (Local knowledge Base) :

- ingestion 
- retrieval 
- generation 
- score 


```bash
fincheck-rag/
├── README.md                     — pipeline order + how to run, same idea as his README
├── .env.example                  — local-only config (Qdrant URL, embedding model name, active dataset)
├── .gitignore                    — excludes data/, .env, caches
├── docker-compose.yml            — Qdrant service only for now (Langfuse profile added later, once you're past skeleton stage)
│
├── docker/
│   └── Dockerfile.notebooks      — Jupyter image, GPU-enabled for local embedding
│
├── notebooks/                    — numbered execution order, prefix tells you which dataset
│   ├── 00_env_check.ipynb
│   ├── 01a_explore_bsard.ipynb
│   ├── 01b_explore_docfinqa.ipynb
│   ├── 02a_chunk_dev_bsard.ipynb
│   ├── 02b_chunk_dev_docfinqa.ipynb
│   ├── 03a_ingest_bsard.ipynb
│   ├── 03b_ingest_docfinqa.ipynb
│   ├── 04a_retrieve_eval_bsard.ipynb
│   ├── 04b_retrieve_eval_docfinqa.ipynb
│   ├── 05_hybrid_tuning.ipynb
│   └── 06_report.ipynb
│
├── src/
│   └── fincheck_rag/              — EMPTY for now. Only gets populated once
│                                     the notebook logic is proven and you're
│                                     tired of copy-pasting the same cell
│                                     between 03a/03b or 04a/04b.
│
├── data/
│   ├── raw/
│   │   ├── bsard/                — corpus + questions files, gitignored
│   │   └── docfinqa/              — test.json, gitignored
│   ├── processed/                — cached chunk outputs per dataset, so you
│   │                                don't re-run chunking every notebook restart
│   └── qdrant_storage/           — ONE bind mount for the whole Qdrant instance.
│                                    Your two collections both live inside it —
│                                    Qdrant separates them internally, you don't
│                                    need two folders for that.
│
└── reports/
    └── benchmark_results.md      — where 06_report.ipynb writes its findings
```

```bash
├── ingestion/
│   ├── chunking.py
│   ├── embeddings.py
│   └── qdrant_upload.py
│
├── pipeline/
│   ├── retriever.py
│   ├── generator.py
│   └── rag.py
│
├── monitoring/
│   └── langfuse.py
│
└── evaluation/
    └── ragas_eval.py
```
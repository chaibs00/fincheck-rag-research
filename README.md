# RAG Benchmarking Pipeline — DocFinQA

Benchmarking a RAG retrieval pipeline on the [DocFinQA](https://huggingface.co/datasets/kensho/DocFinQA) dataset (long-document financial QA), using Qdrant Cloud as the vector store and Harrier embeddings.

## Status

🚧 In progress — chunking + retrieval evaluation done. Generation evaluation (Ragas/Langfuse) not yet started.

## Stack

- **Dataset:** DocFinQA (dev/validation split), streamed with `ijson`
- **Vector store:** Qdrant Cloud
- **Embedding model:** `microsoft/harrier-oss-v1-270m`
- **Chunking:** `RecursiveCharacterTextSplitter`
- **Eval/observability (planned):** Langfuse + Ragas

## What's done so far

### 1. Data ingestion
- Downloaded and streamed the DocFinQA dev split (`ijson`) to avoid loading the full file into memory.
- Extracted `(id, question, context)` records from the raw dataset into `val_records.json`.
- Chunked each `context` with `RecursiveCharacterTextSplitter` and ingested into Qdrant Cloud in batches.
- Chunk payload schema:
  | Field | Description |
  |---|---|
  | `doc_id` | Unique context record identifier (links chunk back to its source record) |
  | `chunk_id` | Unique identifier for the chunk |
  | `text` | Chunk content |
  | `chunk_size` | Chunk size in characters |
  | `source` | Dataset source used to build the knowledge base |

### 2. Retrieval evaluation
Built a batched, memory-safe evaluation notebook:
- Ground truth built directly from Qdrant payloads (`doc_id` → set of `chunk_id`s), not from the raw records, so it stays correct even if ingestion skipped/merged some records.
- Metrics implemented: **Recall@k, Precision@k, NDCG@k, MRR**.
- Retrieval run in batches (query embedding + `query_batch_points`) with explicit memory cleanup (`gc.collect()`, `torch.cuda.empty_cache()`) after each batch to avoid OOM.

#### Results

| Experiment | Chunk size | Overlap | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|---|
| 1 | 12000 | 1000 | 0.8535 | 0.9597 | 0.9853 | 0.8974 |
| 2 | 8000 | 800 | 0.7905 | 0.9459 | 0.9932 | 0.8525 |

Full metric breakdown and analysis in [`retrieval_eval_experiment1.md`](./retrieval_eval_experiment1.md).

**Key finding:** larger chunks (12k/1k) outperform smaller chunks (8k/800) on rank-sensitive metrics (Recall@1, MRR, NDCG), likely because financial QA context (tables + narrative) spans more text than smaller chunks can capture in one piece. Chunk size = 12000 / overlap = 1000 is the current best config and the baseline going forward.

## Next steps

- [ ] Test chunk sizes above 12k to check if recall keeps improving
- [ ] Hybrid search (dense + sparse/BM25) — likely to help most with the ~13-point gap between Recall@1 and Recall@10, since financial text has a lot of exact-match terms (tickers, line items, numbers) that dense embeddings alone can miss
- [ ] Reranking on top of retrieved candidates
- [ ] End-to-end generation evaluation with Ragas + Langfuse (faithfulness, answer relevancy, context precision/recall)
- [ ] Compare against other embedding models (e.g. BGE-M3, Qwen3-Embedding)

## Repo structure

```
DocFinQA/
├── validation/
│   ├── dev.json              # raw dataset file
│   └── val_records.json      # extracted (id, question, context) records
├── retrieval_eval_experiment1.md   # metric definitions + experiment results/analysis
└── README.md                       # this file
```
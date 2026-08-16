# RAG Benchmarking Pipeline — DocFinQA

Benchmarking a RAG **retrieval** pipeline on the [DocFinQA](https://huggingface.co/datasets/kensho/DocFinQA) dataset (long-document financial QA), using Qdrant Cloud as the vector store, dense embeddings from `microsoft/harrier-oss-v1-270m`, and sparse (BM25) embeddings via FastEmbed.

## Goal

Measure how much retrieval quality improves when moving from **pure dense retrieval** to **hybrid retrieval (dense + BM25 sparse, fused with RRF)** on a financial QA corpus — where exact terms (tickers, line items, dates, numbers) matter as much as semantic meaning. Generation-side evaluation (answer quality) is explicitly out of scope for now; this repo is retrieval-only.

## Status

🚧 In progress — chunking, dense ingestion, hybrid (dense + sparse) ingestion, and retrieval evaluation for both are done. Generation evaluation (Ragas/Langfuse) not yet started.

## Stack

- **Dataset:** DocFinQA (`dev` split), streamed with `ijson`
- **Vector store:** Qdrant Cloud
- **Dense embedding model:** `microsoft/harrier-oss-v1-270m`
- **Sparse embedding model:** `Qdrant/bm25` (via FastEmbed)
- **Chunking:** `RecursiveCharacterTextSplitter`
- **Fusion (hybrid):** Reciprocal Rank Fusion (RRF), via Qdrant's `Prefetch` + `FusionQuery`
- **Eval/observability (planned):** Langfuse + Ragas

## Pipeline

### 1. Data ingestion
- Streamed the DocFinQA `dev` split with `ijson` to avoid loading the whole file into memory.
- Extracted `(doc_id, context)` records into `raw_context.json` (and separately `(id, question, context)` into `val_records.json` for evaluation).

### 2. Chunking strategy
- Chunked each `context` with `RecursiveCharacterTextSplitter`:
  - `chunk_size = 12000`, `chunk_overlap = 1000`
  - Separators: `["\n\n", "\n", ". ", " ", ""]`
- Chunk payload schema:

  | Field | Description |
  |---|---|
  | `doc_id` | Unique context record identifier (links chunk back to its source record) |
  | `chunk_id` | Unique identifier for the chunk within its document |
  | `text` | Chunk content |
  | `chunk_size` | Chunk size in characters |
  | `source` | Dataset source used to build the knowledge base |

- 12k/1k was chosen after comparing against a smaller 8k/800 configuration — larger chunks won on rank-sensitive metrics for this dataset (financial text mixes narrative + tables, so smaller chunks tend to cut context awkwardly). See [`retrieval_eval_experiment1.md`](./retrieval_eval_experiment1.md) for the full breakdown.

### 3. Dense ingestion
- Embedded chunks with `microsoft/harrier-oss-v1-270m` (`model.eval()` + `requires_grad_(False)` to avoid unnecessary grad tracking / OOM on Colab GPUs).
- Upserted into a Qdrant Cloud collection (`docfinqa_dense_val_v2`) in retry-safe batches, with a JSONL checkpoint file on Google Drive to make long ingestion jobs resumable across Colab session timeouts.

### 4. Hybrid ingestion (dense + sparse)
- Same chunk set, ingested into a second collection (`docfinqa_hybrid_val_v2`) with **two named vectors per point**:
  - `dense`: `harrier-oss-v1-270m` embeddings (cosine distance)
  - `bm25`: sparse vectors from `Qdrant/bm25` (FastEmbed), with `Modifier.IDF`
- Payload indexes created on `doc_id`, `chunk_id`, and `source` to speed up filtering.
- Same resumable, checkpointed batch-ingestion pattern as dense.

### 5. Retrieval evaluation
Two evaluation paths, run over the same validation queries:

- **Dense-only:** embed the question, `query_batch_points` against the `dense` vector.
- **Hybrid:** embed the question with both the dense model and BM25, then issue a single fused query per question using Qdrant's native fusion:
  - Prefetch top `2×k` candidates from `dense` and top `2×k` from `bm25`
  - Fuse with **RRF** (`Fusion.RRF`)
  - Return the final top-`k`

Shared setup for both:
- **Ground truth** built directly from Qdrant payloads (`doc_id` → set of `chunk_id`s actually ingested), not from the raw dataset — so it stays correct even if some records were skipped or chunked differently during ingestion.
- Retrieval run in **batches** (batched embedding + `query_batch_points`), with explicit memory cleanup (`gc.collect()`, `torch.cuda.empty_cache()`) after every batch to avoid GPU OOM on Colab.
- **Metrics implemented from scratch:** Recall@k, Precision@k, NDCG@k, MRR — computed for k ∈ {1, 3, 5, 10}.

## Results: Dense vs. Hybrid

**Dense Retrieval**

| Metric | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| Recall | 0.8535 | 0.9304 | 0.9597 | 0.9853 |
| Precision | 0.8535 | 0.8632 | 0.8586 | 0.8527 |
| NDCG | 0.8535 | 0.8619 | 0.8590 | 0.8549 |

MRR: **0.8974**

**Hybrid Retrieval (RRF)**

| Metric | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| Recall | 0.8718 | 0.9780 | 0.9853 | 0.9927 |
| Precision | 0.8718 | 0.8755 | 0.8799 | 0.8667 |
| NDCG | 0.8718 | 0.8753 | 0.8785 | 0.8698 |

MRR: **0.9260**

**Key finding:** Hybrid retrieval (dense + BM25, RRF-fused) beats pure dense retrieval on **every single metric**, with the biggest gains at Recall@3 (+4.8 pts) and MRR (+2.9 pts). This confirms the hypothesis that financial QA text — full of tickers, exact line items, and numeric values — benefits from lexical (BM25) matching on top of semantic dense retrieval, especially for getting the right chunk ranked near the top rather than just "somewhere in the top 10."

Dense retrieval already closes most of the Recall@10 gap on its own (0.9853 → 0.9927), so the practical value of hybrid search here is mostly in **ranking quality** (Recall@1/@3, MRR) rather than raw recall — which matters directly for RAG, since only the top few chunks typically get passed to the generator.





"""
Retrieval evaluation pipeline.

Builds ground-truth doc->chunk mappings from what was actually ingested into
Qdrant, then evaluates dense retrieval quality on the DocFinQA validation
questions using recall@k, precision@k, ndcg@k, and MRR.
"""

import gc
import json
import os
from collections import defaultdict
from pathlib import Path

import ijson
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from qdrant_client import QdrantClient, models
from tqdm import tqdm

from embed import MODEL_NAME, load_embedder

DATA_DIR = Path("DocFinQA")
VAL_DIR = DATA_DIR / "validation"


def setup_dirs(data_dir: Path = DATA_DIR, val_dir: Path = VAL_DIR) -> None:
    """Create the data/validation directories if missing."""
    data_dir.mkdir(exist_ok=True)
    val_dir.mkdir(exist_ok=True)


def load_val_split(split: str = "dev", data_dir: Path = DATA_DIR) -> str:
    """Download the DocFinQA validation split from the HF hub."""
    return hf_hub_download(
        repo_id="kensho/DocFinQA",
        filename=f"{split}.json",
        repo_type="dataset",
        local_dir=str(data_dir),
    )


def extract_contexts_queries(source_path: str, save_dir: Path = VAL_DIR) -> list[dict]:
    """Extract {id, question, context} records and save them to val_records.json."""
    records = []
    with open(source_path, "rb") as f:
        for idx, record in enumerate(
            tqdm(ijson.items(f, "item"), desc="Extracting questions and contexts")
        ):
            records.append({"id": idx, "question": record["Question"], "context": record["Context"]})

    save_path = f"{save_dir}/val_records.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(records)} records to {save_path}")
    return records


def connect_qdrant(url: str, api_key: str, cloud_inference: bool = True) -> QdrantClient:
    """Connect to a Qdrant Cloud cluster and sanity-check the connection."""
    try:
        client = QdrantClient(url=url, api_key=api_key, cloud_inference=cloud_inference)
        print("Connected Successfully!")
    except Exception as e:
        print(f"Error connecting to Qdrant: {e}")
        raise
    print(client.get_collections())
    return client


def build_doc_to_chunks_map(client: QdrantClient, collection_name: str, batch_size: int = 1000) -> dict:
    """
    Build a doc_id -> {chunk_id, ...} ground-truth map by scrolling Qdrant
    payloads directly (source of truth for what was actually ingested).
    """
    doc_to_chunks = defaultdict(set)
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            with_payload=["doc_id", "chunk_id"],
            with_vectors=False,
            limit=batch_size,
            offset=offset,
        )
        if not points:
            break
        for p in points:
            doc_to_chunks[p.payload["doc_id"]].add(p.payload["chunk_id"])
        if offset is None:
            break
    return doc_to_chunks


def recall_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    top_k = retrieved_ids[:k]
    return 1.0 if any(rid in relevant_ids for rid in top_k) else 0.0


def precision_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    top_k = retrieved_ids[:k]
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / k


def mrr(retrieved_ids: list, relevant_ids: set) -> float:
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    dcg = 0.0
    for i, rid in enumerate(retrieved_ids[:k]):
        if rid in relevant_ids:
            dcg += 1.0 / np.log2(i + 2)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(
    val_records: list[dict],
    doc_to_chunks: dict,
    embedder,
    client: QdrantClient,
    collection_name: str,
    k_values: tuple = (1, 3, 5, 10),
    query_batch_size: int = 32,
    search_limit: int = 10,
) -> tuple[dict, dict]:
    """Run dense retrieval for every validation question and compute metrics."""
    results = {f"recall@{k}": [] for k in k_values}
    results.update({f"precision@{k}": [] for k in k_values})
    results.update({f"ndcg@{k}": [] for k in k_values})
    results["mrr"] = []

    skipped = 0

    for start in tqdm(range(0, len(val_records), query_batch_size), desc="Evaluating"):
        batch = val_records[start:start + query_batch_size]

        valid_batch = [r for r in batch if r["id"] in doc_to_chunks]
        skipped += len(batch) - len(valid_batch)
        if not valid_batch:
            continue

        questions = [r["question"] for r in valid_batch]

        with torch.no_grad():
            query_vectors = embedder.encode(
                questions,
                batch_size=query_batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        search_requests = [
            models.QueryRequest(query=vec.tolist(), limit=search_limit, with_payload=True)
            for vec in query_vectors
        ]
        batch_responses = client.query_batch_points(collection_name=collection_name, requests=search_requests)

        for record, response in zip(valid_batch, batch_responses):
            relevant_ids = doc_to_chunks[record["id"]]
            retrieved_ids = [pt.payload["chunk_id"] for pt in response.points]

            for k in k_values:
                results[f"recall@{k}"].append(recall_at_k(retrieved_ids, relevant_ids, k))
                results[f"precision@{k}"].append(precision_at_k(retrieved_ids, relevant_ids, k))
                results[f"ndcg@{k}"].append(ndcg_at_k(retrieved_ids, relevant_ids, k))
            results["mrr"].append(mrr(retrieved_ids, relevant_ids))

        del query_vectors, search_requests, batch_responses
        gc.collect()
        torch.cuda.empty_cache()

    print(f"Skipped {skipped} queries with no matching ingested doc")

    summary = {metric: float(np.mean(vals)) for metric, vals in results.items() if vals}
    return summary, results


def main(collection_name: str = "docfinqa_dense_val") -> None:
    """Run the full evaluation pipeline end to end."""
    setup_dirs()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = load_embedder(MODEL_NAME, device=device)

    qdrant_api_key = os.environ["QDRANT_API_KEY"]
    qdrant_cluster_url = os.environ["QDRANT_CLUSTER_URL"]
    client = connect_qdrant(qdrant_cluster_url, qdrant_api_key)

    val_path = load_val_split("dev", DATA_DIR)
    val_records = extract_contexts_queries(val_path, VAL_DIR)

    doc_to_chunks = build_doc_to_chunks_map(client, collection_name)
    print(f"Built ground truth for {len(doc_to_chunks)} docs")

    summary, _raw_results = evaluate_retrieval(
        val_records=val_records,
        doc_to_chunks=doc_to_chunks,
        embedder=embedder,
        client=client,
        collection_name=collection_name,
    )

    for metric, val in summary.items():
        print(f"{metric}: {val:.4f}")


if __name__ == "__main__":
    main()
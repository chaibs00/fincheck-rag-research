

import os 
from pathlib import Path
from tqdm import tqdm
import numpy as np
import torch
import gc
from qdrant_client.models import Distance,SparseVector, QueryRequest, Prefetch, Modifier, PayloadSchemaType, PointStruct, VectorParams, SparseVectorParams,FusionQuery, Fusion
from src.helpers.eval_metrics import recall_at_k, precision_at_k, ndcg_at_k, mrr

QDRANT_API_KEY = os.environ["API_KEY"]
QDRANT_CLUSTER_URL = os.environ["CLUSTER_ENDPOINT"]

DENSE_COLLECTION_NAME = "docfinqa_dense_val"
HYBRID_COLLECTION_NAME = "docfinqa_hybrid_val"


def evaluate_dense_retrieval(
    val_records,
    doc_to_chunks,
    embedder,
    client,
    collection_name,
    k_values=(1, 3, 5, 10),
    query_batch_size=32,
    search_limit=10,
):
    results = {f"recall@{k}": [] for k in k_values}
    results.update({f"precision@{k}": [] for k in k_values})
    results.update({f"ndcg@{k}": [] for k in k_values})
    results["mrr"] = []

    skipped = 0

    for start in tqdm(range(0, len(val_records), query_batch_size), desc="Evaluating"):
        batch = val_records[start:start + query_batch_size]

        # skip queries whose doc has no ingested chunks
        valid_batch = [r for r in batch if r["id"] in doc_to_chunks]
        skipped += len(batch) - len(valid_batch)
        if not valid_batch:
            continue

        questions = [r["question"] for r in valid_batch]

        # embed batch on GPU
        with torch.no_grad():
            query_vectors = embedder.encode(
                questions,
                batch_size=query_batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        # batched search via query_batch_points
        search_requests = [
            QueryRequest(
                query=vec.tolist(),
                limit=search_limit,
                with_payload=True,
            )
            for vec in query_vectors
        ]
        batch_responses = client.query_batch_points(
            collection_name=collection_name,
            requests=search_requests,
        )

        for record, response in zip(valid_batch, batch_responses):
            relevant_ids = doc_to_chunks[record["id"]]
            retrieved_ids = [pt.payload["chunk_id"] for pt in response.points]

            for k in k_values:
                results[f"recall@{k}"].append(recall_at_k(retrieved_ids, relevant_ids, k))
                results[f"precision@{k}"].append(precision_at_k(retrieved_ids, relevant_ids, k))
                results[f"ndcg@{k}"].append(ndcg_at_k(retrieved_ids, relevant_ids, k))
            results["mrr"].append(mrr(retrieved_ids, relevant_ids))

        # free memory each batch
        del query_vectors, search_requests, batch_responses
        gc.collect()
        torch.cuda.empty_cache()

    print(f"Skipped {skipped} queries with no matching ingested doc")

    summary = {metric: float(np.mean(vals)) for metric, vals in results.items() if vals}
    return summary, results




def evaluate_retrieval_hybrid(
    val_records,
    doc_to_chunks,
    embedder,
    sparse_embedder,
    client,
    collection_name,
    k_values=(1, 3, 5, 10),
    query_batch_size=32,
    search_limit=10,
    dense_vector_name="dense",
    sparse_vector_name="bm25",
):
    results = {f"recall@{k}": [] for k in k_values}
    results.update({f"precision@{k}": [] for k in k_values})
    results.update({f"ndcg@{k}": [] for k in k_values})
    results["mrr"] = []

    skipped = 0

    for start in tqdm(range(0, len(val_records), query_batch_size), desc="Evaluating (hybrid)"):
        batch = val_records[start:start + query_batch_size]

        # skip queries whose doc has no ingested chunks
        valid_batch = [r for r in batch if r["id"] in doc_to_chunks]
        skipped += len(batch) - len(valid_batch)
        if not valid_batch:
            continue

        questions = [r["question"] for r in valid_batch]

        # dense: embed batch on GPU
        with torch.no_grad():
            dense_vectors = embedder.encode(
                questions,
                batch_size=query_batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        # sparse: embed batch with FastEmbed (BM25)
        sparse_vectors = list(sparse_embedder.embed(questions))

        # build one hybrid QueryRequest per question, fused with RRF
        search_requests = [
            QueryRequest(
                prefetch=[
                    Prefetch(
                        query=dvec.tolist(),
                        using=dense_vector_name,
                        limit=search_limit * 2,
                    ),
                    Prefetch(
                        query=SparseVector(
                            indices=svec.indices.tolist(),
                            values=svec.values.tolist(),
                        ),
                        using=sparse_vector_name,
                        limit=search_limit * 2,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=search_limit,
                with_payload=True,
            )
            for dvec, svec in zip(dense_vectors, sparse_vectors)
        ]

        batch_responses = client.query_batch_points(
            collection_name=collection_name,
            requests=search_requests,
        )

        for record, response in zip(valid_batch, batch_responses):
            relevant_ids = doc_to_chunks[record["id"]]
            retrieved_ids = [pt.payload["chunk_id"] for pt in response.points]

            for k in k_values:
                results[f"recall@{k}"].append(recall_at_k(retrieved_ids, relevant_ids, k))
                results[f"precision@{k}"].append(precision_at_k(retrieved_ids, relevant_ids, k))
                results[f"ndcg@{k}"].append(ndcg_at_k(retrieved_ids, relevant_ids, k))
            results["mrr"].append(mrr(retrieved_ids, relevant_ids))

        # free memory each batch
        del dense_vectors, sparse_vectors, search_requests, batch_responses
        gc.collect()
        torch.cuda.empty_cache()

    print(f"Skipped {skipped} queries with no matching ingested doc")

    summary = {metric: float(np.mean(vals)) for metric, vals in results.items() if vals}
    return summary, results


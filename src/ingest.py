"""
Qdrant ingestion pipeline.

Connects to Qdrant Cloud, creates the collection (dense vectors + payload
indexes), and embeds/upserts chunk records in batches with retry logic.
"""

import json
import os
import time
import uuid

import torch
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams
from tqdm import tqdm

from embed import MODEL_NAME, load_embedder, get_vector_size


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


def create_collection(client: QdrantClient, collection_name: str, vector_size: int) -> None:
    """Create a Qdrant collection with a dense cosine vector config."""
    try:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        print(f"Collection {collection_name} created successfully")
    except Exception as e:
        print(f"Error creating collection {e}")


def create_payload_indexes(client: QdrantClient, collection_name: str) -> None:
    """Create payload indexes on doc_id (integer) and source (keyword)."""
    client.create_payload_index(
        collection_name=collection_name,
        field_name="doc_id",
        field_schema=PayloadSchemaType.INTEGER,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="source",
        field_schema=PayloadSchemaType.KEYWORD,
    )


def make_point_id(chunk: dict) -> str:
    """Deterministic, collision-free point id from doc_id + chunk_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f'{chunk["doc_id"]}_{chunk["chunk_id"]}'))


def ingest_chunks(
    chunk_file: str,
    model,
    client: QdrantClient,
    collection_name: str,
    batch_size: int,
    num_chunks: int | None = None,
    log_every: int = 20,
    max_retries: int = 5,
    initial_delay: int = 10,
) -> None:
    """Embed chunks in batches and upsert them into Qdrant, with retry/backoff."""
    batch: list[dict] = []
    batches_sent = 0
    points_upserted = 0
    points_failed = 0

    def flush(batch: list[dict]) -> None:
        nonlocal batches_sent, points_upserted, points_failed
        if not batch:
            return

        texts = [c["text"] for c in batch]
        with torch.inference_mode():
            vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        torch.cuda.empty_cache()

        points = [
            PointStruct(id=make_point_id(c), vector=v.tolist(), payload=c)
            for c, v in zip(batch, vectors)
        ]

        retries, delay = 0, initial_delay
        while retries < max_retries:
            try:
                result = client.upsert(collection_name=collection_name, points=points, wait=True)
                batches_sent += 1
                points_upserted += len(points)
                if batches_sent % log_every == 0:
                    live_count = client.count(collection_name=collection_name, exact=True).count
                    print(
                        f"[debug] batches_sent={batches_sent} points_upserted={points_upserted} "
                        f"qdrant_live_count={live_count} last_status={result.status}"
                    )
                return
            except Exception as e:
                retries += 1
                print(f"[error] upsert failed (attempt {retries}/{max_retries}): {type(e).__name__}: {e}")
                if retries < max_retries:
                    print(f"        retrying in {delay}s...")
                    time.sleep(delay)
                    delay *= 2

        print(f"[error] batch permanently failed after {max_retries} retries, doc_ids={[c['doc_id'] for c in batch]}")
        points_failed += len(batch)

    with open(chunk_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=num_chunks, desc="Embedding & Ingesting chunks"):
            batch.append(json.loads(line))
            if len(batch) == batch_size:
                flush(batch)
                batch = []

    flush(batch)  # don't drop the tail

    final_count = client.count(collection_name=collection_name, exact=True).count
    print(
        f"\n[summary] upserted={points_upserted} failed={points_failed} "
        f"batches={batches_sent} qdrant_final_count={final_count}"
    )


def main(
    chunks_file: str = "DocFinQA/chunks/chunks.json",
    collection_name: str = "docfinqa_dense_val_v2",
    batch_size: int = 4,
    num_chunks: int | None = None,
) -> None:
    """Run the full ingestion pipeline: connect, create collection, ingest."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = load_embedder(MODEL_NAME, device=device)
    vector_size = get_vector_size(embedder)

    qdrant_api_key = os.environ["QDRANT_API_KEY"]
    qdrant_cluster_url = os.environ["QDRANT_CLUSTER_URL"]
    client = connect_qdrant(qdrant_cluster_url, qdrant_api_key)

    create_collection(client, collection_name, vector_size)
    create_payload_indexes(client, collection_name)

    ingest_chunks(
        chunks_file,
        embedder,
        client,
        collection_name,
        batch_size=batch_size,
        num_chunks=num_chunks,
    )


if __name__ == "__main__":
    main()
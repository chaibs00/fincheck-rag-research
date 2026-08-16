
import uuid
from tqdm import tqdm
from qdrant_client import QdrantClient
import torch
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams, SparseVector
import time
import json
import os
import gc


def make_point_id(chunk: dict) -> str:
    """Deterministic, collision-free point id from doc_id + chunk_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f'{chunk["doc_id"]}_{chunk["chunk_id"]}'))

def ingest_dense_chunks(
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






def ingest_chunks_hybrid(
    chunk_file,
    model,
    sparse_model,
    client,
    collection_name,
    batch_size,
    num_chunks=None,
    log_every=20,
    progress_file="ingest_progress.jsonl",
):
    # Make sure the parent folder exists.
    # This does NOT recreate or erase the progress file.
    os.makedirs(os.path.dirname(progress_file), exist_ok=True)

    batch = []
    max_retries = 5
    initial_delay = 10

    batches_sent = 0
    points_upserted = 0
    points_failed = 0
    skipped = 0

    def make_key(chunk):
        return f'{chunk["doc_id"]}_{chunk["chunk_id"]}'

    def make_point_id(chunk):
        # Deterministic ID:
        # same doc_id + chunk_id -> same Qdrant point ID
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, make_key(chunk)))

    # --------------------------------------------------
    # Load chunks successfully ingested in previous runs
    # --------------------------------------------------
    done_keys = set()

    if os.path.exists(progress_file):
        with open(progress_file, "r", encoding="utf-8") as pf:
            for line_num, line in enumerate(pf, start=1):
                line = line.strip()

                if not line:
                    continue

                try:
                    done_keys.add(json.loads(line)["key"])
                except Exception as e:
                    print(
                        f"[warning] invalid progress line {line_num}: "
                        f"{line[:100]} ({e})"
                    )

    print(
        f"[resume] found {len(done_keys)} already-ingested chunks, "
        f"will skip them"
    )
    print(f"[progress] using file: {progress_file}")

    # Append mode:
    # creates the file if missing, preserves it if it exists.
    progress_f = open(progress_file, "a", encoding="utf-8")

    # --------------------------------------------------
    # Send one batch to Qdrant
    # --------------------------------------------------
    def flush(batch):
        nonlocal batches_sent, points_upserted, points_failed

        if not batch:
            return

        texts = [chunk["text"] for chunk in batch]

        # Dense embeddings
        with torch.inference_mode():
            dense_vectors = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

        dense_vectors = dense_vectors.tolist()
        torch.cuda.empty_cache()

        # Sparse embeddings
        sparse_vectors = list(sparse_model.embed(texts))

        point_keys = [make_key(chunk) for chunk in batch]
        point_ids = [make_point_id(chunk) for chunk in batch]

        points = [
            PointStruct(
                id=pid,
                vector={
                    "dense": dense_vector,
                    "bm25": SparseVector(
                        indices=sparse_vector.indices.tolist(),
                        values=sparse_vector.values.tolist(),
                    ),
                },
                payload=chunk,
            )
            for chunk, pid, dense_vector, sparse_vector in zip(
                batch,
                point_ids,
                dense_vectors,
                sparse_vectors,
            )
        ]

        retries = 0
        delay = initial_delay
        success = False

        while retries < max_retries:
            try:
                result = client.upsert(
                    collection_name=collection_name,
                    points=points,
                    wait=True,
                )

                batches_sent += 1
                points_upserted += len(points)
                success = True

                if batches_sent % log_every == 0:
                    live_count = client.count(
                        collection_name=collection_name,
                        exact=True,
                    ).count

                    print(
                        f"[debug] batches_sent={batches_sent} "
                        f"points_upserted={points_upserted} "
                        f"qdrant_live_count={live_count} "
                        f"last_status={result.status}"
                    )

                break

            except Exception as e:
                retries += 1

                print(
                    f"[error] upsert failed "
                    f"(attempt {retries}/{max_retries}): "
                    f"{type(e).__name__}: {e}"
                )

                if retries < max_retries:
                    print(f"        retrying in {delay}s...")
                    time.sleep(delay)
                    delay *= 2

        # --------------------------------------------------
        # Only mark progress AFTER Qdrant confirms success
        # --------------------------------------------------
        if success:
            for key in point_keys:
                progress_f.write(json.dumps({"key": key}) + "\n")
                done_keys.add(key)

            progress_f.flush()

        else:
            print(
                f"[error] batch permanently failed after "
                f"{max_retries} retries, "
                f"doc_ids={[chunk['doc_id'] for chunk in batch]}"
            )

            points_failed += len(batch)

        # Cleanup
        del dense_vectors
        del sparse_vectors
        del points
        del texts

        gc.collect()
        torch.cuda.empty_cache()

    # --------------------------------------------------
    # Read chunks and skip completed ones
    # --------------------------------------------------
    with open(chunk_file, "r", encoding="utf-8") as f:
        for line in tqdm(
            f,
            total=num_chunks,
            desc="Embedding & Ingesting chunks",
        ):
            chunk = json.loads(line)

            key = make_key(chunk)

            if key in done_keys:
                skipped += 1
                continue

            batch.append(chunk)

            if len(batch) == batch_size:
                flush(batch)
                batch = []

    # Flush final partial batch
    flush(batch)

    progress_f.close()

    final_count = client.count(
        collection_name=collection_name,
        exact=True,
    ).count

    print(
        f"\n[summary] "
        f"upserted={points_upserted} "
        f"failed={points_failed} "
        f"skipped_already_done={skipped} "
        f"batches={batches_sent} "
        f"qdrant_final_count={final_count}"
    )


















    

    

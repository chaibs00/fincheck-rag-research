"""
Qdrant ingestion pipeline.

Connects to Qdrant Cloud, creates the collection (dense vectors + payload
indexes), and embeds/upserts chunk records in batches with retry logic.
"""

import os
from xmlrpc import client
from qdrant_client.models import Distance, Modifier, PayloadSchemaType, PointStruct, VectorParams, SparseVectorParams
from src.helpers.Qdrant_client import qdrant_client
from src.helpers.ingest_chunk import ingest_dense_chunks, ingest_chunks_hybrid
from src.helpers.load_embedder import load_embedder
from pathlib import Path
from fastembed import SparseTextEmbedding


DENSE_COLLECTION_NAME = "docfinqa_dense_val"
HYBRID_COLLECTION_NAME = "docfinqa_hybrid_val"
QDRANT_API_KEY = os.environ["API_KEY"]
QDRANT_CLUSTER_URL = os.environ["CLUSTER_ENDPOINT"]
EMBEDDING_MODEL = "microsoft/harrier-oss-v1-270m"

CHUNKS_DIR = Path(os.getenv("CHUNKS_DIR"))
CHUNK_FILE = CHUNKS_DIR / "chunks.json"



def ingest_dense(QDRANT_CLUSTER_URL, QDRANT_API_KEY, DENSE_COLLECTION_NAME, VECTOR_SIZE=640): 

    # Connect to Qdrant 
    client = qdrant_client(QDRANT_CLUSTER_URL, QDRANT_API_KEY)

    # Create collection with dense vector config
    client.create_collection(
        collection_name=DENSE_COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

    # Create payload indexes on doc_id (integer) and source (keyword)
    client.create_payload_index(
        collection_name=DENSE_COLLECTION_NAME,
        field_name="doc_id",
        field_schema=PayloadSchemaType.INTEGER,
    )

    # Load embedding model
    embedder = load_embedder(EMBEDDING_MODEL)


    # Ingest & embed chunk :
    CHUNK_FILE = CHUNKS_DIR / "chunks.json"
    ingest_dense_chunks(
        chunk_file=CHUNK_FILE,
        model=embedder,
        client=client,
        collection_name=DENSE_COLLECTION_NAME,
        batch_size=100,
        num_chunks=None,
        log_every=20,
        max_retries=5,
        initial_delay=10,
    )




def ingest_dense_sparse(QDRANT_CLUSTER_URL, QDRANT_API_KEY, SPARSE_COLLECTION_NAME, VECTOR_SIZE = 640):

    # Connect to Qdrant 
    client = qdrant_client(QDRANT_CLUSTER_URL, QDRANT_API_KEY)

    # Create collection with dense vector + sparse config
    try:
        client.create_collection(
            collection_name=SPARSE_COLLECTION_NAME,
            # Dense vectors :
            vectors_config={
                "dense": VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
            },
            # Sparse vectors :
            sparse_vectors_config={
                "bm25": SparseVectorParams(modifier=Modifier.IDF)
            },
        )
    except Exception as e:
        print(f"Error creating collection: {e}")
        return False


    # Create payload indexes on doc_id (integer) and source (keyword)
    client.create_payload_index(
        collection_name=SPARSE_COLLECTION_NAME,
        field_name="doc_id",
        field_schema=PayloadSchemaType.INTEGER,
    )


    # Load sparse model (BM25) :
    sparse_model = SparseTextEmbedding(
        model_name="Qdrant/bm25",
        threads=2,  # cap onnxruntime threads, avoids RAM blowup
    )
    

    # Load embedding model
    embedder = load_embedder(EMBEDDING_MODEL)


    # Ingest & embed chunk :
    CHUNKS_FILE = CHUNKS_DIR / "chunks.json"

    ingest_chunks_hybrid(
        chunk_file=CHUNKS_FILE,
        model=embedder,
        sparse_model=sparse_model,
        client=client,
        collection_name=SPARSE_COLLECTION_NAME,
        batch_size=4
    )





    


























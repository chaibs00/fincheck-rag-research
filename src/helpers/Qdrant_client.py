from qdrant_client import QdrantClient
import os


def qdrant_client(QDRANT_CLUSTER_URL, QDRANT_API_KEY) -> QdrantClient:
    try:
        client = QdrantClient(url=QDRANT_CLUSTER_URL, api_key=QDRANT_API_KEY, cloud_inference=True)
        print(f"Connected Successfully")
        return client
    except Exception as e:
        print(f"Error connecting to Qdrant: {e}")
        raise


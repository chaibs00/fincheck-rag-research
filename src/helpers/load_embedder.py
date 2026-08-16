
from sentence_transformers import SentenceTransformer



def load_embedder(EMBEDDING_MODEL):
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    
    embedder = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cuda"
    )
    
    # Evaluation mode + freeze parameters
    embedder.eval()
    
    for param in embedder.parameters():
        param.requires_grad_(False)
    
    print("Training mode:", embedder.training)
    print(
        "All parameters frozen:",
        all(not param.requires_grad for param in embedder.parameters())
    )

    return embedder


"""
Chunking pipeline for DocFinQA. (recursive character splitting)

"""

import json
from collections import Counter
from pathlib import Path
from textwrap import shorten
import os
import ijson
from huggingface_hub import hf_hub_download
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm
import torch 
import gc 
import uuid

from dotenv import load_dotenv

load_dotenv()


DATA_DIR = Path(os.getenv("DATA_DIR"))
CHUNKS_DIR = Path(os.getenv("CHUNKS_DIR"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE")) # 12k
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP")) # 1k


def chunking(DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP):

    # Create directory for chunks : 
    CHUNKS_DIR.mkdir(exist_ok=True, parent=True)


    # Load the val split : 
    val_path = DATA_DIR / "dev" / "dev.json"
    with open(val_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)


    # Extract and save 'Context' field :
    contexts = []
    with open(val_path, "rb") as f:
        for idx, record in enumerate(
            tqdm(ijson.items(f, "item"), desc="Extracting contexts")
        ):
            contexts.append({"doc_id": idx, "context": record["Context"]})


    # Load Chunker :
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    # Start chunking and save to file :
    chunks_file = CHUNKS_DIR / "chunks.json"
    total_chunks = 0
    with open(chunks_file, "w", encoding="utf-8") as f:
        for document in tqdm(contexts, desc="Chunking contexts"):
            doc_id = document["doc_id"]
            context = document["context"]
            doc_chunks = splitter.split_text(context)
    
            for chunk_id, chunk in enumerate(doc_chunks):
                chunk_record = {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "text": chunk,
                    "chunk_size": len(chunk),
                    "source": "DocFinQA",
                }
                f.write(json.dumps(chunk_record, ensure_ascii=False) + "\n")
                total_chunks += 1

    print(f"Total documents processed: {len(contexts)}")
    print(f"Total chunks generated: {total_chunks}")





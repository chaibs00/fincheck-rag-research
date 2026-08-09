"""
Chunking pipeline for DocFinQA. (recursive character splitting)

Loads the raw DocFinQA split from HuggingFace, extracts the `Context` field
per record, splits each context into overlapping chunks with
RecursiveCharacterTextSplitter, and writes the result to a JSONL file.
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

from dotenv import load_dotenv

load_dotenv()


DATA_DIR = Path(os.getenv("DATA_DIR", "DocFinQA"))
CHUNKS_DIR = Path(os.getenv("CHUNKS_DIR", "DocFinQA/chunks"))
EMBED_DIR = Path(os.getenv("EMBED_DIR", "DocFinQA/embeddings"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "12000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "1000"))


def setup_dirs(data_dir: Path = DATA_DIR, chunks_dir: Path = CHUNKS_DIR, embed_dir: Path = EMBED_DIR) -> None:
    """Create the data/chunks/embeddings directories if missing."""
    data_dir.mkdir(exist_ok=True)
    chunks_dir.mkdir(exist_ok=True)
    embed_dir.mkdir(exist_ok=True)


def load_split(split: str, data_dir: Path = DATA_DIR) -> str:
    """Download a DocFinQA split (e.g. 'train', 'dev') from the HF hub."""
    path = hf_hub_download(
        repo_id="kensho/DocFinQA",
        filename=f"{split}.json",
        repo_type="dataset",
        local_dir=str(data_dir),
    )
    return path


def get_records(path: str, n: int = 3) -> list[dict]:
    """Stream the first n raw records from the dataset file (for inspection)."""
    samples = []
    with open(path, "rb") as f:
        records = ijson.items(f, "item")
        for i, record in enumerate(records):
            samples.append(record)
            if i + 1 == n:
                break
    return samples


def preview_contexts(samples: list[dict], width: int = 800) -> None:
    """Print a shortened preview of the Context field for a list of samples."""
    for i, sample in enumerate(samples, start=1):
        print("=" * 60)
        print(f"Sample {i}")
        if "Context" in sample:
            print(shorten(sample["Context"], width=width, placeholder="..."))


def extract_and_save_contexts(source_path: str, save_dir: Path = CHUNKS_DIR) -> list[dict]:
    """
    Stream records from source_path, extract the 'Context' field, assign a
    unique doc_id, and save to raw_context.json.
    """
    contexts = []
    with open(source_path, "rb") as f:
        for idx, record in enumerate(
            tqdm(ijson.items(f, "item"), desc="Extracting contexts")
        ):
            contexts.append({"doc_id": idx, "context": record["Context"]})

    save_path = f"{save_dir}/raw_context.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(contexts, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(contexts)} contexts to {save_path}")
    return contexts


def verify_context_lengths(contexts: list[dict], expected_num_records: int) -> None:
    """Sanity check that all expected records were extracted."""
    context_lengths = [len(item["context"]) for item in contexts]
    if len(context_lengths) == expected_num_records:
        print("All Context records were saved")
    else:
        print("There are missing contexts")
        print(f"Missing records: {expected_num_records - len(context_lengths)}")


def chunk_contexts_to_file(
    contexts: list[dict],
    output_path: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> int:
    """Split each context into chunks and write them as JSONL to output_path."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    total_chunks = 0
    with open(output_path, "w", encoding="utf-8") as f:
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
    return total_chunks


def load_some_chunks(chunk_file: str, n: int = 3) -> list[dict]:
    """Load the first n chunk records from a JSONL chunk file (for inspection)."""
    chunks = []
    with open(chunk_file, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            chunks.append(json.loads(line))
    return chunks


def average_chunk_size(chunk_file: str, total_chunks: int | None = None) -> float:
    """Compute the average chunk size (chars) across a JSONL chunk file."""
    total_size = 0
    count = 0
    with open(chunk_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=total_chunks, desc="Calculating chunk sizes"):
            chunk = json.loads(line)
            total_size += chunk["chunk_size"]
            count += 1
    return total_size / count if count else 0.0


def analyze_chunks_per_document(chunks_file: str, total_chunks: int | None = None, show_samples: int = 10) -> Counter:
    """Count how many chunks were generated per document."""
    chunks_per_doc = Counter()
    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Counting chunks"):
            chunk = json.loads(line)
            chunks_per_doc[chunk["doc_id"]] += 1

    print(f"Total documents: {len(chunks_per_doc)}")
    if total_chunks is not None:
        print(f"Total chunks: {total_chunks}")

    print(f"\nFirst {show_samples} documents:")
    for doc_id, count in list(chunks_per_doc.items())[:show_samples]:
        print(f"Document {doc_id}: {count} chunks")

    return chunks_per_doc


def main(split: str = "train", expected_num_records: int | None = None) -> None:
    """Run the full chunking pipeline end to end."""
    setup_dirs()

    split_path = load_split(split, DATA_DIR)

    contexts = extract_and_save_contexts(split_path, CHUNKS_DIR)
    if expected_num_records is not None:
        verify_context_lengths(contexts, expected_num_records)

    chunks_file = f"{CHUNKS_DIR}/chunks.json"
    num_chunks = chunk_contexts_to_file(contexts, chunks_file)

    avg_size = average_chunk_size(chunks_file, total_chunks=num_chunks)
    print(f"\nAverage chunk size: {avg_size:.2f} characters")

    analyze_chunks_per_document(chunks_file, total_chunks=num_chunks)


if __name__ == "__main__":
    main()
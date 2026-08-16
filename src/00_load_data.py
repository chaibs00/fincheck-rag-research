
"""
Loading data from HuggingFace Hub.
Handles HuggingFace authentication and downloading the train/dev/test
splits from the hub.
"""

import os
import subprocess
from pathlib import Path
from huggingface_hub import hf_hub_download
from huggingface_hub import login
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR"))
REPO_ID = os.getenv("REPO_ID")
HF_TOKEN = os.getenv("HF_TOKEN")


def load_data(DATA_DIR, REPO_ID, HF_TOKEN):


    # Create main data directory if it doesn't exist
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Hugging Face login
    if not HF_TOKEN:
        print("[error] No HuggingFace token provided")
        return False

    try:
        login(token=HF_TOKEN)
        print("[info] HuggingFace login successful")
    except Exception as e:
        print(f"[error] HuggingFace login failed: {e}")
        return False


    # Load all data splits
    for split in ("train", "dev", "test"):

        # Create a directory for this split
        split_dir = DATA_DIR / split
        split_dir.mkdir(parents=True, exist_ok=True)

        try:
            path = hf_hub_download(
                repo_id=REPO_ID,
                filename=f"{split}.json",
                repo_type="dataset",
                local_dir=str(split_dir),
            )

            print(f"[info] {split} split downloaded: {path}")

        except Exception as e:
            print(f"[error] Failed to download split '{split}': {e}")
            return False

    return True




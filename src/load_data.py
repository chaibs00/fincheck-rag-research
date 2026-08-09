
"""
Loading data from HuggingFace Hub.
Handles HuggingFace authentication and downloading the train/dev/test
splits from the hub.
"""

import os
import subprocess
from pathlib import Path
from huggingface_hub import hf_hub_download
from dotenv import load_dotenv

load_dotenv()


DATA_DIR = Path(os.getenv("DATA_DIR", "DocFinQA"))
REPO_ID = os.getenv("REPO_ID", "kensho/DocFinQA")


def setup_dirs(data_dir: Path = DATA_DIR) -> None:
    """Create the data directory if missing."""
    data_dir.mkdir(exist_ok=True)


def hf_login(hf_token: str | None = None) -> bool:
    """Log in to HuggingFace using the provided token or the HF_TOKEN env var."""
    token = hf_token or os.environ.get("HF_TOKEN")
    if not token:
        print("[error] No HuggingFace token provided (set HF_TOKEN or pass hf_token)")
        return False

    try:
        subprocess.run(
            ["hf", "auth", "login", "--token", token],
            check=True,
            capture_output=True,
            text=True,
        )
        print("HuggingFace login successful")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[error] HuggingFace login failed: {e.stderr}")
        return False
    except FileNotFoundError:
        print("[error] 'hf' CLI not found — is huggingface_hub installed with the CLI extra?")
        return False


def load_set(split: str, data_dir: Path = DATA_DIR) -> str | None:
    """Download a DocFinQA split (train/dev/test) from the HF hub."""
    try:
        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=f"{split}.json",
            repo_type="dataset",
            local_dir=str(data_dir),
        )
        return path
    except Exception as e:
        print(f"[error] Failed to load split '{split}': {e}")
        return None


def load_all_splits(data_dir: Path = DATA_DIR) -> dict:
    """Load train, dev, and test splits, skipping any that fail."""
    splits = {}
    for split in ("train", "dev", "test"):
        path = load_set(split, data_dir)
        if path is not None:
            splits[split] = path
    return splits


def main() -> dict:
    """Set up dirs, log in to HF, and download all DocFinQA splits."""
    setup_dirs()

    if not hf_login():
        print("[warning] Continuing without HF login — download may fail for gated datasets")

    return load_all_splits()


if __name__ == "__main__":
    paths = main()
    for split, path in paths.items():
        print(f"{split}: {path}")



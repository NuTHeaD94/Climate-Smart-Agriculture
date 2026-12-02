"""Resolve original or temporary review dataset locations."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
except ImportError:
    pass


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REVIEW_DIR = PROJECT_ROOT / "data" / "review_2005_2022"


def get_dataset_mode() -> str:
    mode = os.getenv("DATASET_MODE", "review").strip().lower()
    return "review" if mode == "review" else "original"


def get_dataset_dir() -> Path:
    return REVIEW_DIR if get_dataset_mode() == "review" else RAW_DIR


def get_raw_csv_path(filename: str) -> Path:
    review_path = REVIEW_DIR / filename
    if get_dataset_mode() == "review" and review_path.exists():
        return review_path
    return RAW_DIR / filename

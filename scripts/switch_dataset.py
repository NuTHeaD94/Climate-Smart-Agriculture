"""Switch between original raw data and temporary review copies."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ENV_PATH = PROJECT_ROOT / ".env"
BACKUP_DIR = PROJECT_ROOT / "data" / "backups" / "original_raw"
REVIEW_DIR = PROJECT_ROOT / "data" / "review_2005_2022"


def switch(mode: str) -> int:
    source = BACKUP_DIR if mode == "original" else REVIEW_DIR
    if not source.exists():
        raise FileNotFoundError(f"Dataset directory not found: {source}")

    files = sorted(source.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in: {source}")

    lines = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    output = []
    replaced = False
    for line in lines:
        if line.strip().startswith("DATASET_MODE="):
            output.append(f"DATASET_MODE={mode}")
            replaced = True
        else:
            output.append(line)
    if not replaced:
        output.append(f"DATASET_MODE={mode}")
    ENV_PATH.write_text("\n".join(output) + "\n", encoding="utf-8")
    print(f"Switched mode to {mode}; original raw CSV files were not overwritten")
    return len(files)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1].lower() not in {"original", "review"}:
        print("Usage: python scripts/switch_dataset.py original|review")
        raise SystemExit(2)
    try:
        switch(sys.argv[1].lower())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

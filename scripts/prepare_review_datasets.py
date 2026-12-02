"""Create reversible 2005-2022 review copies and preserve original raw CSV files."""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
BACKUP_DIR = PROJECT_ROOT / "data" / "backups" / "original_raw"
REVIEW_DIR = PROJECT_ROOT / "data" / "review_2005_2022"
MANIFEST_PATH = PROJECT_ROOT / "data" / "review_dataset_manifest.json"
sys.path.insert(0, str(PROJECT_ROOT))

from src.components.crop_policy import SUPPORTED_CROPS


YEAR_COLUMNS = {
    "crop_production_india.csv": ("crop_year",),
    "india_crop_production_district.csv": ("Crop_Year",),
}


def backup_originals() -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for csv_path in sorted(RAW_DIR.glob("*.csv")):
        backup_path = BACKUP_DIR / csv_path.name
        if not backup_path.exists():
            shutil.copy2(csv_path, backup_path)


def shift_review_year(value: object) -> object:
    if pd.isna(value):
        return value
    year = int(value)
    if 1997 <= year <= 2014:
        return year + 8
    return year


def prepare_review_datasets() -> dict:
    backup_originals()
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "temporary_review_period": "2005-2022",
        "year_mapping": "1997-2014 -> 2005-2022 (+8); all other year values unchanged",
        "year_mapping_is_temporary": True,
        "supported_crops": SUPPORTED_CROPS,
        "files": {},
    }

    for csv_path in sorted(RAW_DIR.glob("*.csv")):
        original = pd.read_csv(csv_path)
        review = original.copy()

        year_columns = YEAR_COLUMNS.get(csv_path.name, ())
        for year_column in year_columns:
            if year_column in review.columns:
                review[year_column] = review[year_column].map(shift_review_year)

        output_path = REVIEW_DIR / csv_path.name
        review.to_csv(output_path, index=False)

        file_manifest = {
            "original_rows": int(len(original)),
            "review_rows": int(len(review)),
            "year_columns": list(year_columns),
        }
        unchanged_year_values = {}
        for year_column in year_columns:
            if year_column not in original.columns:
                continue
            original_years = pd.to_numeric(original[year_column], errors="coerce")
            unchanged_years = (
                original_years.loc[~original_years.between(1997, 2014)]
                .dropna()
                .astype(int)
                .value_counts()
                .sort_index()
            )
            if not unchanged_years.empty:
                unchanged_year_values[year_column] = {
                    str(int(year)): int(count)
                    for year, count in unchanged_years.items()
                }
        if unchanged_year_values:
            file_manifest["unchanged_year_values"] = unchanged_year_values
        manifest["files"][csv_path.name] = file_manifest

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    manifest = prepare_review_datasets()
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

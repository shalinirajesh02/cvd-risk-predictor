"""Dataset acquisition, schema validation, and stratified splitting for Indian CVD data."""

import json
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    COLUMN_ALIASES,
    DATASET_FILENAME,
    EXPECTED_COLUMNS,
    ID_COLUMN,
    MENDELEY_API_FILES_URL,
    MENDELEY_DOI,
    NON_INVASIVE_EXCLUDED,
    PHYSIOLOGICAL_BOUNDS,
    TARGET_COLUMN,
)


def download_indian_cvd_dataset(
    dest_dir: str | Path = "data",
    filename: str = DATASET_FILENAME,
    overwrite: bool = False,
) -> Path:
    """Download the Indian Cardiovascular Disease Dataset from Mendeley Data.

    Source: Doppala & Bhattacharyya, Mendeley Data DOI 10.17632/dzz48mvjht.1 (CC BY 4.0).
    """
    dest_path = Path(dest_dir)
    dest_path.mkdir(parents=True, exist_ok=True)
    target_file = dest_path / filename

    if target_file.exists() and not overwrite:
        return target_file

    req = urllib.request.Request(
        MENDELEY_API_FILES_URL,
        headers={"User-Agent": "Mozilla/5.0 (ClinicalCVD-Research/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            files_meta = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"Could not query Mendeley Data API ({MENDELEY_API_FILES_URL}): {exc}. "
            f"Please download '{DATASET_FILENAME}' manually from "
            f"https://data.mendeley.com/datasets/dzz48mvjht/1 and place it at '{target_file}'."
        ) from exc

    files_list = files_meta.get("files", []) if isinstance(files_meta, dict) else files_meta
    download_url: Optional[str] = None
    if isinstance(files_list, list):
        for item in files_list:
            if item.get("filename") == filename or str(item.get("filename", "")).endswith(".csv"):
                content_details = item.get("content_details") or {}
                download_url = content_details.get("download_url") or item.get("download_url")
                if not download_url and item.get("id"):
                    download_url = (
                        f"https://data.mendeley.com/public-files/datasets/dzz48mvjht/"
                        f"files/{item['id']}/file_downloaded"
                    )
                break

    if not download_url:
        raise RuntimeError(
            f"Could not resolve download URL for '{filename}' from Mendeley Data ({MENDELEY_DOI}). "
            f"Please download it manually from https://data.mendeley.com/datasets/dzz48mvjht/1."
        )

    dl_req = urllib.request.Request(
        download_url,
        headers={"User-Agent": "Mozilla/5.0 (ClinicalCVD-Research/1.0)"},
    )
    with urllib.request.urlopen(dl_req, timeout=60) as resp, open(target_file, "wb") as fh:
        fh.write(resp.read())

    return target_file


def load_and_validate_dataset(csv_path: str | Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Load the Indian hospital CSV and run schema + clinical sanity checks."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    df.columns = [col.strip() for col in df.columns]
    df = df.rename(columns=COLUMN_ALIASES)

    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing expected columns {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    raw_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Check physiological ranges without silently altering clinical edge values
    out_of_range_counts: Dict[str, int] = {}
    for col, (low, high) in PHYSIOLOGICAL_BOUNDS.items():
        if col in df.columns:
            mask = (df[col] < low) | (df[col] > high)
            count = int(mask.sum())
            if count > 0:
                out_of_range_counts[col] = count

    # Note zero serum cholesterol if present (known artifact in some hospital tabular sets)
    zero_chol_count = int((df["serumcholestrol"] == 0).sum())

    target_counts = df[TARGET_COLUMN].value_counts().to_dict()
    audit_report: Dict[str, object] = {
        "source_doi": MENDELEY_DOI,
        "csv_path": os.fspath(path),
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "duplicate_rows_removed": duplicate_rows,
        "missing_values_total": int(df.isna().sum().sum()),
        "target_distribution": {str(k): int(v) for k, v in target_counts.items()},
        "out_of_bounds_counts": out_of_range_counts,
        "zero_cholesterol_count": zero_chol_count,
    }
    return df, audit_report


def get_feature_columns(feature_set: str = "full") -> List[str]:
    """Return predictive feature names for 'full' or 'non_invasive' screening mode."""
    base_features = [c for c in EXPECTED_COLUMNS if c not in (ID_COLUMN, TARGET_COLUMN)]
    if feature_set == "full":
        return base_features
    if feature_set == "non_invasive":
        return [c for c in base_features if c not in NON_INVASIVE_EXCLUDED]
    raise ValueError(f"Unsupported feature_set '{feature_set}'. Use 'full' or 'non_invasive'.")


def prepare_splits(
    df: pd.DataFrame,
    feature_set: str = "full",
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create stratified train/test splits keeping patientid out of features."""
    feature_cols = get_feature_columns(feature_set)
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

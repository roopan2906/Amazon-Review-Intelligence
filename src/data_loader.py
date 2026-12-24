"""Dataset loading and validation (Module 1).

Loads a raw Amazon review CSV/JSON file, maps known source schemas
(Datafiniti, Amazon Fine Food, McAuley-Lab Amazon Reviews, Vine, ...)
onto a canonical schema, and reports structure / quality issues.
"""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Canonical column -> possible source column names (lower-cased, stripped).
COLUMN_ALIASES: dict[str, list[str]] = {
    "product_name": ["name", "product_name", "product", "title_product", "product_title", "productid", "product_id", "asin", "parent_asin"],
    "product_id": ["asins", "asin", "parent_asin", "product_id", "productid", "id"],
    "brand": ["brand", "manufacturer", "brand_name"],
    "rating": ["reviews.rating", "rating", "overall", "score", "star_rating", "stars", "product_rating"],
    "review_text": ["reviews.text", "review_text", "reviewtext", "text", "review_body", "review", "content"],
    "review_title": ["reviews.title", "review_title", "summary", "title", "headline", "review_header"],
    "review_date": ["reviews.date", "review_date", "reviewtime", "date", "timestamp", "unixreviewtime", "time"],
    "reviewer_name": ["reviews.username", "reviewer_name", "reviewername", "username", "user", "author_name"],
    "helpful_votes": ["reviews.numhelpful", "helpful_votes", "helpful", "helpfulnessnumerator", "helpful_vote", "numhelpful"],
    "category": ["categories", "category", "main_category", "primarycategories"],
}

REQUIRED_CANONICAL = ["rating", "review_text"]


def _normalise(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_")


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename source columns to canonical names where a match exists."""
    lookup = {_normalise(c): c for c in df.columns}
    rename: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in rename.values():
            continue
        for alias in aliases:
            key = _normalise(alias)
            if key in lookup and lookup[key] not in rename:
                rename[lookup[key]] = canonical
                break
    if rename:
        logger.info("Column mapping: %s", rename)
        df = df.rename(columns=rename)
    return df


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a raw dataset file into a DataFrame with canonical columns.

    Supports CSV (with a tolerant python-engine fallback for malformed
    lines, as found in some Datafiniti mirrors), JSON lines and
    gzip-compressed JSON lines.

    Raises:
        FileNotFoundError: if *path* does not exist.
        ValueError: if required columns cannot be found.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place a CSV in dataset/raw/ "
            "or pass --raw <path>. See dataset/raw/README.md."
        )
    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            df = pd.read_csv(path, low_memory=False)
        except pd.errors.ParserError:
            logger.warning("Strict CSV parse failed; retrying with tolerant parser (bad lines skipped).")
            df = pd.read_csv(path, engine="python", on_bad_lines="skip")
    elif suffix in {".json", ".gz"}:
        opener = gzip.open if suffix == ".gz" else open
        records = []
        with opener(path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        df = pd.DataFrame(records)
    else:
        raise ValueError(f"Unsupported dataset format: {path.suffix!r}. Use .csv, .json or .json.gz.")

    df = map_columns(df)
    validate_dataset(df)
    logger.info("Loaded %s rows x %s columns from %s", df.shape[0], df.shape[1], path)
    return df


def validate_dataset(df: pd.DataFrame) -> None:
    """Raise ValueError if required canonical columns are missing."""
    missing = [c for c in REQUIRED_CANONICAL if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required column(s): {missing}. "
            f"Found columns: {list(df.columns)}. "
            "Provide a dataset with review text and a 1-5 rating column."
        )


def find_raw_dataset(raw_dir: str | Path) -> Path:
    """Return the first CSV/JSON file in *raw_dir* (deterministic order)."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")
    candidates = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".csv", ".json", ".gz"} and p.name.lower() != "readme.md"
    )
    if not candidates:
        raise FileNotFoundError(
            f"No dataset file found in {raw_dir}. Download the dataset and place it there "
            "(see dataset/raw/README.md)."
        )
    return candidates[0]


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """Return a structural summary: shape, missing values, duplicates, dtypes."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "missing_values": {str(k): int(v) for k, v in df.isna().sum().items() if v > 0},
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
    }


def log_dataset_summary(df: pd.DataFrame) -> dict:
    """Log and return the dataset summary (Module 1 output)."""
    summary = get_dataset_summary(df)
    logger.info("Dataset summary: %s", summary)
    return summary

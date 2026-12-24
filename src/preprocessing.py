"""Data cleaning and preprocessing (Module 2).

Produces a clean, analysis-ready DataFrame while preserving the original
review text in ``original_review_text``. VADER needs punctuation and
capitalisation cues, so text cleaning here normalises whitespace and
removes non-printable characters but deliberately keeps punctuation.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_NON_PRINTABLE = re.compile(r"[^\x09\x0a\x0d\x20-\x7e]")
_WHITESPACE = re.compile(r"\s+")


def clean_review_text(text: object) -> str:
    """Normalise a single review text.

    - Non-string / missing values become an empty string.
    - Non-printable characters are removed.
    - Runs of whitespace collapse to a single space.
    Punctuation is preserved (VADER relies on it).
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    cleaned = _NON_PRINTABLE.sub(" ", str(text))
    return _WHITESPACE.sub(" ", cleaned).strip()


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case, strip and underscore column names."""
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean *df* and return an analysis-ready copy.

    Steps: standardise columns, preserve original text, clean text,
    drop exact duplicates, drop rows with missing/empty review text or
    missing/invalid ratings (outside 1-5), parse dates, fill missing
    product/brand with sensible placeholders.
    """
    df = standardize_columns(df)
    if "review_text" not in df.columns or "rating" not in df.columns:
        raise ValueError("preprocess() requires 'review_text' and 'rating' columns.")

    df = df.copy()
    df["original_review_text"] = df["review_text"].astype(object).where(df["review_text"].notna(), "")
    df["review_text"] = df["review_text"].apply(clean_review_text)

    before = len(df)
    df = df.drop_duplicates()
    logger.info("Removed %d exact duplicate rows.", before - len(df))

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    invalid_rating = df["rating"].isna() | ~df["rating"].between(1, 5)
    logger.info("Dropping %d rows with missing/invalid rating.", int(invalid_rating.sum()))
    df = df.loc[~invalid_rating].copy()
    df["rating"] = df["rating"].astype(float)

    empty_text = df["review_text"].str.len() == 0
    logger.info("Dropping %d rows with empty review text.", int(empty_text.sum()))
    df = df.loc[~empty_text].copy()

    if "review_date" in df.columns:
        df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce", utc=True)
    if "product_name" in df.columns:
        fallback = df.get("product_id", pd.Series(["Unknown Product"] * len(df), index=df.index))
        df["product_name"] = df["product_name"].fillna(fallback).replace("", "Unknown Product")
    else:
        df["product_name"] = "Unknown Product"
    if "brand" in df.columns:
        df["brand"] = df["brand"].fillna("Unknown").replace("", "Unknown")
    else:
        df["brand"] = "Unknown"
    if "review_title" in df.columns:
        df["review_title"] = df["review_title"].fillna("")

    df = df.reset_index(drop=True)
    # Drop bulky source-only columns (keys, source URLs, ...) to keep
    # processed exports lean; keep everything else.
    bulky = [c for c in ("keys", "sourceurls", "reviews.sourceurls", "dateadded",
                         "dateseen", "reviews.dateadded", "reviews.dateseen",
                         "reviews.id", "reviews.didpurchase", "reviews.usercity",
                         "reviews.userprovince", "usercity", "userprovince",
                         "didpurchase", "id") if c in df.columns]
    if bulky:
        logger.info("Dropping bulky source columns: %s", bulky)
        df = df.drop(columns=bulky)
    logger.info("Preprocessing complete: %d rows retained.", len(df))
    return df


def save_processed(df: pd.DataFrame, path: str | Path) -> Path:
    """Export *df* to CSV, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved processed dataset to %s (%d rows).", path, len(df))
    return path

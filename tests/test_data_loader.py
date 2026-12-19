"""Tests for dataset loading / validation (Module 1) and CSV export."""

import pandas as pd
import pytest

from src.data_loader import get_dataset_summary, map_columns, validate_dataset
from src.report_generator import export_dataframe


def test_map_columns_datafiniti_schema():
    df = pd.DataFrame({"name": ["P"], "brand": ["B"], "reviews.rating": [5],
                       "reviews.text": ["Great"], "reviews.date": ["2020-01-01"]})
    out = map_columns(df)
    for col in ("product_name", "brand", "rating", "review_text", "review_date"):
        assert col in out.columns


def test_validate_dataset_missing_required_raises():
    with pytest.raises(ValueError):
        validate_dataset(pd.DataFrame({"foo": [1]}))


def test_dataset_summary_counts_missing_and_duplicates():
    df = pd.DataFrame({"rating": [5, 5, None], "review_text": ["a", "a", "b"]})
    summary = get_dataset_summary(df)
    assert summary["rows"] == 3
    assert summary["duplicate_rows"] == 1
    assert summary["missing_values"]["rating"] == 1


def test_export_dataframe_roundtrip(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    path = export_dataframe(df, tmp_path / "out.csv")
    assert path.exists()
    assert len(pd.read_csv(path)) == 2

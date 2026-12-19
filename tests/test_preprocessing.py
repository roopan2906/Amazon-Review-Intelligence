"""Tests for preprocessing (Module 2)."""

import pandas as pd
import pytest

from src.preprocessing import clean_review_text, preprocess


def test_clean_review_text_normalises_whitespace():
    assert clean_review_text("  Great   product!!\n Loved it. ") == "Great product!! Loved it."


def test_clean_review_text_handles_missing():
    assert clean_review_text(None) == ""
    assert clean_review_text(float("nan")) == ""


def test_clean_review_text_preserves_punctuation_for_vader():
    assert "!" in clean_review_text("Amazing!!! Best ever!!!")


def test_preprocess_drops_duplicates_and_invalid_ratings():
    df = pd.DataFrame({
        "review_text": ["Great product!", "Great product!", "Bad", "", "Okay"],
        "rating": [5, 5, 9, 3, None],
        "product_name": ["A", "A", "B", "C", "D"],
        "brand": ["X", "X", "X", "X", "X"],
    })
    out = preprocess(df)
    # duplicate removed, rating 9 invalid, empty text dropped, NaN rating dropped
    assert len(out) == 1
    assert out.iloc[0]["review_text"] == "Great product!"
    assert out.iloc[0]["original_review_text"] == "Great product!"


def test_preprocess_requires_columns():
    with pytest.raises(ValueError):
        preprocess(pd.DataFrame({"foo": [1]}))


def test_preprocess_fills_missing_product_and_brand():
    df = pd.DataFrame({"review_text": ["Nice"], "rating": [4]})
    out = preprocess(df)
    assert out.iloc[0]["product_name"] == "Unknown Product"
    assert out.iloc[0]["brand"] == "Unknown"

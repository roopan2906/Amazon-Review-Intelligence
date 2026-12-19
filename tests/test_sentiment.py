"""Tests for VADER sentiment analysis (Module 3)."""

import pandas as pd
import pytest

from src.sentiment_analyzer import SentimentAnalyzer, classify_sentiment


@pytest.mark.parametrize("score,expected", [
    (0.9, "Positive"), (0.05, "Positive"),
    (-0.9, "Negative"), (-0.05, "Negative"),
    (0.0, "Neutral"), (0.04, "Neutral"), (-0.04, "Neutral"),
])
def test_classify_sentiment_thresholds(score, expected):
    assert classify_sentiment(score) == expected


def test_analyze_positive_text():
    result = SentimentAnalyzer().analyze_text("I absolutely love this product! It is amazing and wonderful!")
    assert result["sentiment_label"] == "Positive"
    assert result["compound_score"] > 0.05
    assert result["positive_score"] > result["negative_score"]


def test_analyze_negative_text():
    result = SentimentAnalyzer().analyze_text("Terrible product. It broke immediately and is a complete waste of money.")
    assert result["sentiment_label"] == "Negative"
    assert result["compound_score"] < -0.05


def test_analyze_empty_and_missing_text_is_neutral():
    analyser = SentimentAnalyzer()
    for text in ("", None, float("nan"), "   "):
        result = analyser.analyze_text(text)
        assert result["sentiment_label"] == "Neutral"
        assert result["compound_score"] == 0.0


def test_analyze_dataframe_adds_columns():
    df = pd.DataFrame({"review_text": ["Great!", "Awful.", "It is a product."]})
    out = SentimentAnalyzer().analyze_dataframe(df)
    for col in ("positive_score", "negative_score", "neutral_score", "compound_score", "sentiment_label"):
        assert col in out.columns
    assert len(out) == 3
    assert set(out["sentiment_label"]).issubset({"Positive", "Negative", "Neutral"})


def test_analyze_dataframe_missing_column_raises():
    with pytest.raises(ValueError):
        SentimentAnalyzer().analyze_dataframe(pd.DataFrame({"x": [1]}))

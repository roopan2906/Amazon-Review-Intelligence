"""NLP sentiment analysis with VADER (Module 3).

For every review we compute the VADER polarity scores
(positive / negative / neutral / compound) and classify the review
using the standard thresholds:

    compound >=  0.05 -> Positive
    compound <= -0.05 -> Negative
    otherwise         -> Neutral
"""

from __future__ import annotations

import logging

import nltk
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

logger = logging.getLogger(__name__)

POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05


def classify_sentiment(compound_score: float) -> str:
    """Classify a VADER compound score into Positive / Negative / Neutral."""
    if compound_score >= POSITIVE_THRESHOLD:
        return "Positive"
    if compound_score <= NEGATIVE_THRESHOLD:
        return "Negative"
    return "Neutral"


class SentimentAnalyzer:
    """Thin wrapper around NLTK's VADER SentimentIntensityAnalyzer.

    If the NLTK VADER lexicon cannot be downloaded (e.g. offline
    environments), falls back to the ``vaderSentiment`` package, which
    ships the identical VADER lexicon and algorithm.
    """

    def __init__(self) -> None:
        self._analyser = None
        try:
            try:
                nltk.data.find("sentiment/vader_lexicon.zip")
            except LookupError:
                logger.info("Downloading VADER lexicon...")
                nltk.download("vader_lexicon", quiet=True)
            self._analyser = SentimentIntensityAnalyzer()
        except Exception as exc:  # LookupError / network failure
            logger.warning("NLTK VADER unavailable (%s); trying vaderSentiment fallback.", exc)
            try:
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer as _Fallback
                self._analyser = _Fallback()
            except ImportError as fallback_exc:
                raise RuntimeError(
                    "VADER lexicon not found and vaderSentiment is not installed. "
                    "Run: python -c \"import nltk; nltk.download('vader_lexicon')\" "
                    "or pip install vaderSentiment."
                ) from fallback_exc

    def analyze_text(self, text: object) -> dict:
        """Return VADER scores for one text; empty/invalid text -> neutral 0s."""
        if text is None or (isinstance(text, float) and pd.isna(text)):
            text = ""
        text = str(text).strip()
        if not text:
            return {"positive_score": 0.0, "negative_score": 0.0,
                    "neutral_score": 1.0, "compound_score": 0.0,
                    "sentiment_label": "Neutral"}
        scores = self._analyser.polarity_scores(text)
        compound = float(scores["compound"])
        return {
            "positive_score": float(scores["pos"]),
            "negative_score": float(scores["neg"]),
            "neutral_score": float(scores["neu"]),
            "compound_score": compound,
            "sentiment_label": classify_sentiment(compound),
        }

    def analyze_dataframe(self, df: pd.DataFrame, text_column: str = "review_text") -> pd.DataFrame:
        """Add the five sentiment columns to a copy of *df*."""
        if text_column not in df.columns:
            raise ValueError(f"Text column {text_column!r} not found in DataFrame.")
        df = df.copy()
        results = [self.analyze_text(t) for t in df[text_column]]
        for col in ("positive_score", "negative_score", "neutral_score", "compound_score", "sentiment_label"):
            df[col] = [r[col] for r in results]
        logger.info("Sentiment analysis complete for %d reviews.", len(df))
        return df


def analyze_sentiment(df: pd.DataFrame, text_column: str = "review_text") -> pd.DataFrame:
    """Convenience function: run VADER over *df* and return the result."""
    return SentimentAnalyzer().analyze_dataframe(df, text_column=text_column)

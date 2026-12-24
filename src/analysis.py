"""Exploratory data analysis (Module 4).

Every function guards against missing columns and returns an empty /
``None`` result with a logged note instead of raising, so the pipeline
never produces misleading conclusions from insufficient data.
"""

from __future__ import annotations

import logging
import re
from collections import Counter

import pandas as pd

logger = logging.getLogger(__name__)

STOPWORDS = {
    "the", "and", "a", "an", "of", "to", "in", "is", "it", "i", "this", "that",
    "for", "with", "as", "on", "was", "are", "be", "by", "or", "at", "from",
    "my", "we", "you", "they", "he", "she", "his", "her", "their", "our",
    "your", "me", "him", "them", "us", "so", "but", "not", "have", "has",
    "had", "do", "does", "did", "will", "would", "can", "could", "should",
    "very", "just", "like", "get", "got", "one", "all", "more", "than",
    "when", "what", "which", "who", "how", "if", "there", "here", "out",
    "up", "about", "into", "over", "after", "before", "because", "also",
    "product", "amazon", "item", "thing", "things", "way", "use", "using",
    "used", "works", "work", "good", "great", "best", "really", "much",
}


def _require(df: pd.DataFrame, columns: list[str], label: str) -> bool:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        logger.warning("%s skipped: missing column(s) %s.", label, missing)
        return False
    return True


def compute_overall_stats(df: pd.DataFrame) -> dict:
    """Overall dataset statistics (Module 4A)."""
    stats: dict = {"total_reviews": int(len(df))}
    if _require(df, ["rating"], "Overall stats"):
        stats["average_rating"] = round(float(df["rating"].mean()), 3)
    if _require(df, ["product_name"], "Overall stats"):
        stats["unique_products"] = int(df["product_name"].nunique())
    if "brand" in df.columns:
        stats["unique_brands"] = int(df["brand"].nunique())
    else:
        stats["unique_brands"] = None
    if "sentiment_label" in df.columns:
        counts = df["sentiment_label"].value_counts()
        stats["positive_reviews"] = int(counts.get("Positive", 0))
        stats["negative_reviews"] = int(counts.get("Negative", 0))
        stats["neutral_reviews"] = int(counts.get("Neutral", 0))
    return stats


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Counts and percentages per sentiment label (Module 4B)."""
    if not _require(df, ["sentiment_label"], "Sentiment distribution"):
        return pd.DataFrame()
    counts = df["sentiment_label"].value_counts()
    total = len(df)
    out = pd.DataFrame({
        "count": counts,
        "percentage": (counts / total * 100).round(2) if total else counts,
    })
    return out.reindex(["Positive", "Neutral", "Negative"]).dropna(how="all")


def product_analysis(df: pd.DataFrame, min_reviews: int = 5) -> dict:
    """Product-wise rating / sentiment summaries (Module 4C)."""
    if not _require(df, ["product_name", "rating"], "Product analysis"):
        return {}
    grouped = df.groupby("product_name")
    avg_rating = grouped["rating"].mean().round(3).sort_values(ascending=False)
    review_count = grouped.size().sort_values(ascending=False)
    result: dict = {"average_rating_by_product": avg_rating,
                    "review_count_by_product": review_count}
    if "sentiment_label" in df.columns:
        pivot = (df.groupby(["product_name", "sentiment_label"]).size()
                   .unstack(fill_value=0))
        for col in ("Positive", "Negative", "Neutral"):
            if col not in pivot.columns:
                pivot[col] = 0
        pivot = pivot[["Positive", "Neutral", "Negative"]]
        pivot["total"] = pivot.sum(axis=1)
        pivot["positive_pct"] = (pivot["Positive"] / pivot["total"] * 100).round(2)
        pivot["negative_pct"] = (pivot["Negative"] / pivot["total"] * 100).round(2)
        # Only rank products with a minimum number of reviews to avoid
        # misleading conclusions from tiny samples.
        eligible = pivot[pivot["total"] >= min_reviews]
        result["sentiment_by_product"] = pivot
        result["top_positive_products"] = eligible.sort_values("positive_pct", ascending=False).head(10)
        result["top_negative_products"] = eligible.sort_values("negative_pct", ascending=False).head(10)
    return result


def brand_analysis(df: pd.DataFrame) -> dict:
    """Brand-wise review counts, ratings and sentiment (Module 4D)."""
    if not _require(df, ["brand", "rating"], "Brand analysis"):
        return {"note": "Brand column not available in this dataset; brand analysis cannot be performed."}
    grouped = df.groupby("brand")
    result: dict = {"review_count_by_brand": grouped.size().sort_values(ascending=False),
                    "average_rating_by_brand": grouped["rating"].mean().round(3).sort_values(ascending=False)}
    if "sentiment_label" in df.columns:
        pivot = (df.groupby(["brand", "sentiment_label"]).size().unstack(fill_value=0))
        for col in ("Positive", "Negative", "Neutral"):
            if col not in pivot.columns:
                pivot[col] = 0
        pivot = pivot[["Positive", "Neutral", "Negative"]]
        pivot["total"] = pivot.sum(axis=1)
        pivot["positive_pct"] = (pivot["Positive"] / pivot["total"] * 100).round(2)
        pivot["negative_pct"] = (pivot["Negative"] / pivot["total"] * 100).round(2)
        result["sentiment_by_brand"] = pivot
    return result


def rating_analysis(df: pd.DataFrame) -> dict:
    """Star-rating distribution and rating-vs-sentiment (Module 4E)."""
    if not _require(df, ["rating"], "Rating analysis"):
        return {}
    result: dict = {"rating_distribution": df["rating"].value_counts().sort_index()}
    if "sentiment_label" in df.columns:
        result["rating_vs_sentiment"] = (
            df.groupby(["rating", "sentiment_label"]).size().unstack(fill_value=0))
    if "compound_score" in df.columns:
        result["avg_compound_by_rating"] = df.groupby("rating")["compound_score"].mean().round(3)
    return result


def keyword_analysis(df: pd.DataFrame, sentiment_label: str | None = None,
                     top_n: int = 20) -> pd.Series:
    """Most frequent content words, optionally within one sentiment (Module 4F)."""
    if not _require(df, ["review_text"], "Keyword analysis"):
        return pd.Series(dtype=int)
    sub = df if sentiment_label is None else df[df["sentiment_label"] == sentiment_label]
    counter: Counter = Counter()
    for text in sub["review_text"].astype(str):
        words = re.findall(r"[a-z]{3,}", text.lower())
        counter.update(w for w in words if w not in STOPWORDS)
    return pd.Series(dict(counter.most_common(top_n)), name="count")


def time_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly review counts and mean compound score (Module 4G)."""
    if not _require(df, ["review_date"], "Time analysis"):
        return pd.DataFrame()
    sub = df.dropna(subset=["review_date"]).copy()
    if sub.empty:
        logger.warning("Time analysis skipped: no valid review dates.")
        return pd.DataFrame()
    sub["year_month"] = sub["review_date"].dt.to_period("M").astype(str)
    grouped = sub.groupby("year_month")
    out = pd.DataFrame({"review_count": grouped.size()})
    if "compound_score" in df.columns:
        out["avg_compound_score"] = grouped["compound_score"].mean().round(3)
    if "rating" in df.columns:
        out["avg_rating"] = grouped["rating"].mean().round(3)
    return out


def generate_key_findings(stats: dict, sentiment_dist: pd.DataFrame,
                          product_res: dict, brand_res: dict,
                          rating_res: dict, time_df: pd.DataFrame) -> list[str]:
    """Build honest, data-grounded key findings (no invented conclusions)."""
    findings: list[str] = []
    total = stats.get("total_reviews", 0)
    findings.append(f"The dataset contains {total:,} analysed reviews.")
    if stats.get("average_rating") is not None:
        findings.append(f"Average product rating is {stats['average_rating']:.2f} out of 5.")
    if not sentiment_dist.empty:
        top = sentiment_dist["percentage"].idxmax()
        findings.append(
            f"{top} sentiment dominates at {sentiment_dist.loc[top, 'percentage']:.1f}% of reviews "
            f"(VADER compound thresholds +/-0.05).")
    if product_res.get("top_negative_products") is not None and not product_res["top_negative_products"].empty:
        worst = product_res["top_negative_products"].index[0]
        pct = product_res["top_negative_products"].iloc[0]["negative_pct"]
        findings.append(f"Highest negative-feedback product (min. reviews applied): {worst} ({pct:.1f}% negative).")
    if brand_res.get("note"):
        findings.append(brand_res["note"])
    elif brand_res.get("review_count_by_brand") is not None:
        top_brand = brand_res["review_count_by_brand"].index[0]
        findings.append(f"Most-reviewed brand: {top_brand} "
                        f"({brand_res['review_count_by_brand'].iloc[0]:,} reviews).")
    if rating_res.get("rating_distribution") is not None:
        dist = rating_res["rating_distribution"]
        findings.append(f"Most common star rating: {int(dist.idxmax())} stars ({int(dist.max()):,} reviews).")
    if time_df.empty:
        findings.append("Time-based trend analysis could not be performed (no usable review dates).")
    else:
        findings.append(f"Reviews span {time_df.index.min()} to {time_df.index.max()} "
                        f"({len(time_df)} months with reviews).")
    return findings

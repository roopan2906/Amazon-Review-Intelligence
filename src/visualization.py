"""Data visualisation with Matplotlib / Seaborn (Module 5).

All charts share one style, use readable labels and are saved at
300 DPI into ``visualizations/``. Charts whose required data is
missing are skipped with a logged warning (never faked).
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import analysis

logger = logging.getLogger(__name__)

SENTIMENT_COLORS = {"Positive": "#2e7d32", "Negative": "#c62828", "Neutral": "#757575"}
PALETTE = "deep"


def _setup() -> None:
    sns.set_theme(style="whitegrid", palette=PALETTE)
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300,
                         "axes.titlesize": 13, "axes.labelsize": 11})


def _save(fig, output_dir: Path, name: str) -> Path:
    path = output_dir / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved chart: %s", path)
    return path


def _short(text: object, width: int = 42) -> str:
    text = str(text)
    return text if len(text) <= width else text[: width - 1] + "…"


def create_all_visualizations(df: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    """Generate every applicable chart; return the list of saved files."""
    _setup()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    dist = analysis.sentiment_distribution(df)

    # 1. Overall sentiment distribution (bar)
    if not dist.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = [SENTIMENT_COLORS.get(i, "#333333") for i in dist.index]
        ax.bar(dist.index, dist["count"], color=colors)
        ax.set_title("Overall Sentiment Distribution")
        ax.set_xlabel("Sentiment"); ax.set_ylabel("Number of reviews")
        for i, v in enumerate(dist["count"]):
            ax.text(i, v, f"{v:,}", ha="center", va="bottom")
        saved.append(_save(fig, output_dir, "01_sentiment_distribution.png"))

        # 2. Sentiment percentage pie
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.pie(dist["percentage"], labels=[f"{i}\n{p:.1f}%" for i, p in zip(dist.index, dist["percentage"])],
               colors=colors, autopct="", startangle=90)
        ax.set_title("Sentiment Share (%)")
        saved.append(_save(fig, output_dir, "02_sentiment_percentage_pie.png"))

    # 3. Product rating distribution
    if "rating" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.countplot(data=df, x="rating", ax=ax, color="#1565c0")
        ax.set_title("Distribution of Star Ratings")
        ax.set_xlabel("Star rating"); ax.set_ylabel("Number of reviews")
        saved.append(_save(fig, output_dir, "03_rating_distribution.png"))

    # 4. Average rating by product (top 15 by review count)
    prod = analysis.product_analysis(df)
    if prod.get("average_rating_by_product") is not None:
        counts = prod["review_count_by_product"].head(15)
        avg = prod["average_rating_by_product"].loc[counts.index]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh([_short(i) for i in avg.index][::-1], avg.values[::-1], color="#6a1b9a")
        ax.set_title("Average Rating by Product (most-reviewed products)")
        ax.set_xlabel("Average rating"); ax.set_xlim(0, 5)
        saved.append(_save(fig, output_dir, "04_avg_rating_by_product.png"))

    # 5. Brand-wise sentiment comparison
    brand = analysis.brand_analysis(df)
    if brand.get("sentiment_by_brand") is not None and not brand["sentiment_by_brand"].empty:
        b = brand["sentiment_by_brand"]
        fig, ax = plt.subplots(figsize=(10, 6))
        x = [_short(i, 28) for i in b.index]
        ax.bar(x, b["positive_pct"], label="Positive %", color=SENTIMENT_COLORS["Positive"])
        ax.bar(x, b["negative_pct"], bottom=b["positive_pct"], label="Negative %", color=SENTIMENT_COLORS["Negative"])
        ax.set_title("Brand-wise Sentiment Comparison (% of brand reviews)")
        ax.set_ylabel("Share of reviews (%)"); ax.legend()
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        saved.append(_save(fig, output_dir, "05_brand_sentiment_comparison.png"))

    # 6. Positive vs negative comparison
    if not dist.empty and {"Positive", "Negative"}.issubset(dist.index):
        fig, ax = plt.subplots(figsize=(8, 5))
        sub = dist.loc[["Positive", "Negative"]]
        ax.bar(sub.index, sub["count"], color=[SENTIMENT_COLORS["Positive"], SENTIMENT_COLORS["Negative"]])
        ax.set_title("Positive vs Negative Reviews")
        ax.set_ylabel("Number of reviews")
        saved.append(_save(fig, output_dir, "06_positive_vs_negative.png"))

    # 7. Compound sentiment score distribution
    if "compound_score" in df.columns:
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.histplot(df["compound_score"], bins=40, kde=True, ax=ax, color="#ef6c00")
        ax.axvline(0.05, color=SENTIMENT_COLORS["Positive"], linestyle="--", label="+0.05 threshold")
        ax.axvline(-0.05, color=SENTIMENT_COLORS["Negative"], linestyle="--", label="-0.05 threshold")
        ax.set_title("Compound Sentiment Score Distribution (VADER)")
        ax.set_xlabel("Compound score"); ax.set_ylabel("Number of reviews"); ax.legend()
        saved.append(_save(fig, output_dir, "07_compound_score_distribution.png"))

    # 8. Rating vs sentiment comparison
    rating_res = analysis.rating_analysis(df)
    if rating_res.get("rating_vs_sentiment") is not None:
        rv = rating_res["rating_vs_sentiment"]
        fig, ax = plt.subplots(figsize=(9, 5))
        bottom = pd.Series(0, index=rv.index, dtype=float)
        for label in ("Positive", "Neutral", "Negative"):
            if label in rv.columns:
                ax.bar(rv.index.astype(str), rv[label], bottom=bottom,
                       label=label, color=SENTIMENT_COLORS[label])
                bottom = bottom + rv[label]
        ax.set_title("Sentiment Composition by Star Rating")
        ax.set_xlabel("Star rating"); ax.set_ylabel("Number of reviews"); ax.legend()
        saved.append(_save(fig, output_dir, "08_rating_vs_sentiment.png"))

    # 9 / 10. Top 10 positive / negative products
    for key, title, fname, col in (
        ("top_positive_products", "Top 10 Positively Reviewed Products", "09_top_positive_products.png", "positive_pct"),
        ("top_negative_products", "Top 10 Negatively Reviewed Products", "10_top_negative_products.png", "negative_pct"),
    ):
        top = prod.get(key)
        if top is not None and not top.empty:
            top = top.head(10)
            fig, ax = plt.subplots(figsize=(10, 6))
            color = SENTIMENT_COLORS["Positive"] if "positive" in key else SENTIMENT_COLORS["Negative"]
            ax.barh([_short(i) for i in top.index][::-1], top[col].values[::-1], color=color)
            ax.set_title(title); ax.set_xlabel("Share of product reviews (%)")
            saved.append(_save(fig, output_dir, fname))

    # 11. Frequently occurring review keywords
    keywords = analysis.keyword_analysis(df, top_n=20)
    if not keywords.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(keywords.index[::-1], keywords.values[::-1], color="#00897b")
        ax.set_title("Most Frequently Occurring Review Keywords")
        ax.set_xlabel("Occurrences")
        saved.append(_save(fig, output_dir, "11_top_keywords.png"))

    # 12. Monthly sentiment trends
    time_df = analysis.time_analysis(df)
    if not time_df.empty and "avg_compound_score" in time_df.columns:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(time_df.index, time_df["avg_compound_score"], marker="o", color="#1565c0")
        ax.axhline(0, color="grey", linestyle="--")
        ax.set_title("Monthly Average Compound Sentiment Score")
        ax.set_xlabel("Year-month"); ax.set_ylabel("Mean compound score")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        saved.append(_save(fig, output_dir, "12_monthly_sentiment_trends.png"))

    logger.info("Visualisation complete: %d charts saved.", len(saved))
    return saved

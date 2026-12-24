"""Amazon Review Intelligence - end-to-end pipeline entry point.

Usage:
    python main.py [--raw PATH] [--min-reviews N]

Pipeline: load -> preprocess -> VADER sentiment -> EDA -> charts -> report.
Outputs land in dataset/processed/, visualizations/ and reports/.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src import analysis, visualization  # noqa: E402
from src.data_loader import find_raw_dataset, load_dataset, log_dataset_summary  # noqa: E402
from src.preprocessing import preprocess, save_processed  # noqa: E402
from src.report_generator import export_dataframe, generate_summary_report  # noqa: E402
from src.sentiment_analyzer import analyze_sentiment  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("main")


def main() -> int:
    parser = argparse.ArgumentParser(description="Amazon Review Intelligence pipeline")
    parser.add_argument("--raw", default=None, help="Path to raw CSV/JSON dataset")
    parser.add_argument("--min-reviews", type=int, default=5,
                        help="Minimum reviews for product ranking (default: 5)")
    args = parser.parse_args()

    raw_path = Path(args.raw) if args.raw else find_raw_dataset(BASE_DIR / "dataset" / "raw")
    logger.info("Using raw dataset: %s", raw_path)

    # Module 1 - loading
    raw_df = load_dataset(raw_path)
    log_dataset_summary(raw_df)

    # Module 2 - preprocessing
    cleaned = preprocess(raw_df)
    save_processed(cleaned, BASE_DIR / "dataset" / "processed" / "cleaned_reviews.csv")

    # Module 3 - sentiment analysis
    analysed = analyze_sentiment(cleaned)
    export_dataframe(analysed, BASE_DIR / "dataset" / "processed" / "sentiment_analyzed_reviews.csv")

    # Module 4 - EDA
    stats = analysis.compute_overall_stats(analysed)
    dist = analysis.sentiment_distribution(analysed)
    prod = analysis.product_analysis(analysed, min_reviews=args.min_reviews)
    brand = analysis.brand_analysis(analysed)
    rating = analysis.rating_analysis(analysed)
    time_df = analysis.time_analysis(analysed)
    findings = analysis.generate_key_findings(stats, dist, prod, brand, rating, time_df)
    logger.info("Overall stats: %s", stats)
    logger.info("Sentiment distribution:\n%s", dist)
    for finding in findings:
        logger.info("Finding: %s", finding)

    # Module 5 - visualisation
    charts = visualization.create_all_visualizations(analysed, BASE_DIR / "visualizations")

    # Module 7 - reporting
    generate_summary_report(stats, findings, charts, BASE_DIR / "reports" / "summary_report.md")

    logger.info("Pipeline finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

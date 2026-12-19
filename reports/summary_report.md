# Amazon Review Intelligence - Summary Report

## Overall statistics

- **total_reviews**: 14963
- **average_rating**: 4.57
- **unique_products**: 41
- **unique_brands**: 5
- **positive_reviews**: 13405
- **negative_reviews**: 890
- **neutral_reviews**: 668

## Key findings

- The dataset contains 14,963 analysed reviews.
- Average product rating is 4.57 out of 5.
- Positive sentiment dominates at 89.6% of reviews (VADER compound thresholds +/-0.05).
- Highest negative-feedback product (min. reviews applied): B00QFQRELG (32.9% negative).
- Most-reviewed brand: Amazon (13,468 reviews).
- Most common star rating: 5 stars (10,156 reviews).
- Reviews span 2011-11 to 2018-04 (43 months with reviews).

## Generated visualisations

- `01_sentiment_distribution.png`
- `02_sentiment_percentage_pie.png`
- `03_rating_distribution.png`
- `04_avg_rating_by_product.png`
- `05_brand_sentiment_comparison.png`
- `06_positive_vs_negative.png`
- `07_compound_score_distribution.png`
- `08_rating_vs_sentiment.png`
- `09_top_positive_products.png`
- `10_top_negative_products.png`
- `11_top_keywords.png`
- `12_monthly_sentiment_trends.png`

_Generated automatically by `src/report_generator.py`. All figures are computed from the processed dataset._

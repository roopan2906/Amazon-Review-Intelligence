# Amazon Review Intelligence – Sentiment Analysis & Product Insights

An NLP-powered customer review analytics project using Python, Pandas and
VADER to analyse Amazon product reviews, classify customer sentiment,
identify product trends, and generate business-intelligence insights.

![Sentiment distribution](visualizations/01_sentiment_distribution.png)

## 1. Project overview

This project is an automated review-intelligence pipeline: it loads a raw
Amazon review dataset, cleans it, scores every review with the VADER
sentiment algorithm, runs exploratory analysis, produces professional
charts, and prepares the data + specification for an interactive Power BI
dashboard. Everything is modular, tested and reproducible from a single
command (`python main.py`).

## 2. Abstract

Unstructured customer feedback is converted into structured analytical
information. Each review receives VADER polarity scores (positive, negative,
neutral, compound) and a Positive / Negative / Neutral label. Aggregations
by product, brand, star rating, keywords and time surface satisfaction
patterns that a business can act on — without fabricating data or
over-claiming from small samples.

## 3. Problem statement

Amazon-scale review data is too large and unstructured for manual reading.
Sellers and analysts need automated, trustworthy answers to: *How satisfied
are customers overall? Which products/brands attract negative feedback?
Do star ratings agree with the language customers use? Are opinions
changing over time?* This project answers those questions with a
reproducible NLP + BI pipeline.

## 4. Project objectives

- Process at least 10,000 real Amazon reviews.
- Classify each review as Positive, Negative or Neutral using VADER.
- Produce clean, sentiment-analysed datasets ready for BI tools.
- Deliver EDA, 12 professional visualisations and a Power BI dashboard
  specification with DAX measures.
- Keep the codebase modular, tested and documented for portfolio use.

## 5. Technology stack

| Area | Technology |
|---|---|
| Language | Python 3.10+ |
| Data processing | Pandas, NumPy |
| NLP | NLTK, VADER `SentimentIntensityAnalyzer`, regular expressions |
| Visualisation | Matplotlib, Seaborn |
| Business intelligence | Microsoft Power BI (spec + DAX in `dashboard/`) |
| Environment | VS Code, Jupyter Notebook |
| Version control | Git, GitHub |

## 6. System architecture

```
Raw CSV ──► data_loader ──► preprocessing ──► sentiment_analyzer (VADER)
                                                        │
                              ┌─────────────────────────┼─────────────────────────┐
                              ▼                         ▼                         ▼
                           analysis (EDA)      visualization (12 charts)   report_generator
                              │                         │                         │
                              └─────────────────────────┴─────────────────────────┘
                                                        ▼
                              dataset/processed/sentiment_analyzed_reviews.csv
                                                        ▼
                                              Power BI dashboard (dashboard/)
```

## 7. Dataset information and source

- **Dataset:** Datafiniti *Amazon Consumer Reviews of Amazon Products*
  (Kaggle: `datafiniti/consumer-reviews-of-amazon-products`, file `1429_1.csv`).
- **Mirror used:** `AmazonReviews.csv` (15,000 rows) from the public GitHub
  repository [Anrighe/Gestione-Informazione-2022-2023](https://github.com/Anrighe/Gestione-Informazione-2022-2023).
  Full details and download instructions: [`dataset/raw/README.md`](dataset/raw/README.md).
- **Fields used:** product name, ASIN, brand, category, review date,
  star rating, review text/title, reviewer name, helpful votes.
- **Size:** 15,000 rows in file; 14,996 parseable (4 malformed lines skipped
  by the tolerant parser); **14,963 reviews analysed** after removing
  33 rows with missing ratings. No reviews were fabricated, scraped or
  synthesised by this project. The raw file is not committed to Git
  (redistribution/size) — see `.gitignore`.
- The loader also accepts Amazon Fine Food Reviews CSV and McAuley-Lab
  Amazon Reviews JSON/JSON.GZ schemas (see `src/data_loader.py`).

## 8. Project folder structure

```
Amazon-Review-Intelligence/
├── dataset/
│   ├── raw/                  # place raw CSV here (git-ignored) + README
│   └── processed/            # cleaned_reviews.csv, sentiment_analyzed_reviews.csv (regenerated)
├── notebooks/                # 01–04 executed Jupyter notebooks
├── src/
│   ├── data_loader.py        # Module 1: loading, schema mapping, validation
│   ├── preprocessing.py      # Module 2: cleaning / preprocessing
│   ├── sentiment_analyzer.py # Module 3: VADER sentiment analysis
│   ├── analysis.py           # Module 4: exploratory data analysis
│   ├── visualization.py      # Module 5: Matplotlib/Seaborn charts
│   └── report_generator.py   # Module 7: exports & summary report
├── visualizations/           # 12 charts (300 DPI PNG)
├── dashboard/                # dax_measures.md, dashboard_design.md
├── reports/                  # summary_report.md (generated)
├── tests/                    # pytest suite (22 tests)
├── main.py                   # end-to-end pipeline entry point
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 9. Installation instructions

```bash
git clone https://github.com/roopan2906/Amazon-Review-Intelligence.git
cd Amazon-Review-Intelligence
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon')"
```

> Offline fallback: if the VADER lexicon cannot be downloaded, install
> `pip install vaderSentiment` — the analyser automatically falls back to
> the identical VADER implementation bundled with that package.

## 10. How to run the project

1. Download the dataset (see §7) and place the CSV in `dataset/raw/`
   (e.g. as `amazon_reviews.csv`).
2. Run the full pipeline:

   ```bash
   python main.py
   ```

   Outputs: `dataset/processed/cleaned_reviews.csv`,
   `dataset/processed/sentiment_analyzed_reviews.csv`, 12 charts in
   `visualizations/`, and `reports/summary_report.md`.
3. Optional flags: `python main.py --raw <path> --min-reviews 10`
   (`--min-reviews` sets the minimum review count for product rankings).
4. Run the notebooks in `notebooks/` (01–04) for an interactive walkthrough,
   or run tests: `python -m pytest tests/ -q`.

## 11. Module explanations

| Module | File | Responsibility |
|---|---|---|
| 1. Loading | `src/data_loader.py` | CSV/JSON loading, source-schema → canonical mapping, structure/missing/duplicate/dtype summary, column validation |
| 2. Preprocessing | `src/preprocessing.py` | Deduplication, missing text/rating handling, whitespace & character normalisation (punctuation preserved for VADER), rating validation (1–5), date parsing, original text preserved |
| 3. Sentiment | `src/sentiment_analyzer.py` | VADER polarity scores + Positive/Negative/Neutral classification, empty-text handling |
| 4. EDA | `src/analysis.py` | Overall stats, sentiment/product/brand/rating/keyword/time analysis; guards against missing columns |
| 5. Visualisation | `src/visualization.py` | 12 consistent-style charts saved at 300 DPI |
| 6. Power BI | `dashboard/` | DAX measures + full dashboard build specification (no fake `.pbix`) |
| 7. Reporting | `src/report_generator.py` | CSV exports + Markdown summary report with key findings |

## 12. Sentiment classification methodology

NLTK's VADER (`SentimentIntensityAnalyzer`) scores each review's text:

- `positive_score`, `negative_score`, `neutral_score` — polarity proportions
- `compound_score` — normalised overall sentiment in [-1, 1]

Classification thresholds (standard VADER practice):

| Compound score | Label |
|---|---|
| ≥ 0.05 | Positive |
| ≤ -0.05 | Negative |
| otherwise | Neutral |

Empty or missing text yields a neutral 0.0 compound score. VADER is a
lexicon/rule-based analyser tuned for social-media-style text; it is not a
trained classifier, so labels should be read as *estimated* sentiment.

## 13. Sample analytical results (actual execution)

Computed from the 14,963 analysed reviews (`python main.py`):

| Metric | Value |
|---|---|
| Total reviews analysed | 14,963 |
| Average star rating | 4.57 / 5 |
| Unique products | 41 (29 named products + ASIN fallbacks where names were missing) |
| Unique brands | 5 |
| Positive reviews | 13,405 (89.6%) |
| Negative reviews | 890 (5.9%) |
| Neutral reviews | 668 (4.5%) |
| Most common star rating | 5 stars (10,156 reviews) |
| Review date span | Nov 2011 – Apr 2018 (43 months with reviews) |
| Most-reviewed product | Fire Tablet 7" (4,508 reviews) |
| Most-reviewed brand | Amazon (13,468 reviews, ~90% of data) |

Mean VADER compound score rises monotonically with star rating
(1★: 0.01, 2★: 0.06, 3★: 0.33, 4★: 0.60, 5★: 0.68), i.e. the language of
reviews broadly agrees with the stars given. Most frequent content words:
*tablet, kindle, love, easy, bought, price, fire, read* — consistent with a
tablet/e-reader-heavy catalogue.

## 14. Visualisations

All 12 charts are in [`visualizations/`](visualizations/) (300 DPI):

![Sentiment share](visualizations/02_sentiment_percentage_pie.png)
![Rating distribution](visualizations/03_rating_distribution.png)
![Compound score distribution](visualizations/07_compound_score_distribution.png)
![Monthly sentiment trend](visualizations/12_monthly_sentiment_trends.png)

Full list: `01_sentiment_distribution`, `02_sentiment_percentage_pie`,
`03_rating_distribution`, `04_avg_rating_by_product`,
`05_brand_sentiment_comparison`, `06_positive_vs_negative`,
`07_compound_score_distribution`, `08_rating_vs_sentiment`,
`09_top_positive_products`, `10_top_negative_products`,
`11_top_keywords`, `12_monthly_sentiment_trends` (all `.png`).

## 15. Power BI dashboard

Power BI Desktop is unavailable in the build environment, so — rather than
fabricating a `.pbix` file — the project ships:

- [`dashboard/dax_measures.md`](dashboard/dax_measures.md) — all KPI/percentage
  DAX measures (Total Reviews, Average Rating, Positive %, Satisfaction
  Index, monthly helpers, …).
- [`dashboard/dashboard_design.md`](dashboard/dashboard_design.md) — the
  complete *Amazon Review Intelligence Dashboard* specification: data model
  (fact + calendar table), six pages (Executive Overview, Sentiment
  Analysis, Product Performance, Brand Intelligence, Customer Feedback,
  Trend Analysis), slicers (Product, Brand, Rating, Sentiment, Date),
  visual standards and step-by-step build instructions.

Data source for the dashboard: `dataset/processed/sentiment_analyzed_reviews.csv`
(regenerate with `python main.py`).

## 16. Key insights

1. **Overwhelmingly positive corpus:** 89.6% of reviews are VADER-positive
   and the average rating is 4.57/5 — satisfaction is high in this sample.
2. **Stars and language agree:** mean compound score increases steadily
   from 1★ to 5★, supporting the validity of both signals.
3. **Negative feedback is concentrated:** only 890 negative reviews (5.9%);
   product rankings with a minimum-review threshold identify the products
   needing attention (see `visualizations/10_top_negative_products.png`).
4. **Catalogue skew:** the dataset is dominated by Amazon tablets/e-readers
   (Fire, Kindle) and one brand (~90% Amazon), so brand-level conclusions
   are limited — an honest limitation, not a finding about the market.
5. **Time trend needs care:** monthly mean compound score declines after
   late 2017, but the product mix also changes over time, so this should
   not be read as a pure satisfaction decline without controlling for
   product composition.

## 17. Limitations

- Single dataset snapshot (2011–2018, tablet/e-reader heavy, one dominant
  brand); results do not generalise to all Amazon categories or to today.
- 2,286 raw rows lacked a product name; those use the ASIN as identifier.
- VADER is lexicon-based: sarcasm, domain slang and aspect-level sentiment
  (e.g. "great screen, terrible battery") are not modelled.
- Product rankings apply a minimum-review threshold (default 5) to avoid
  misleading conclusions from tiny samples.

## 18. Future enhancements

- Aspect-based sentiment analysis (screen, battery, price, …).
- Transformer-based sentiment models (e.g. BERT) benchmarked against VADER.
- Topic modelling (LDA) over review text; review helpfulness weighting.
- Automated Power BI refresh / scheduled pipeline runs.
- A Streamlit/Flask demo app for single-review sentiment scoring.

## 19. Testing

```bash
python -m pytest tests/ -q   # 22 passed
```

Tests cover dataset loading/validation, missing-value and duplicate
handling, text preprocessing, VADER score generation and classification
thresholds, invalid-input handling, and CSV export round-trips.

## 20. Author and contribution

Built as a portfolio project by the repository owner
([roopan2906](https://github.com/roopan2906)) with AI-assisted development.
Code is MIT-licensed (see `LICENSE`); the underlying Amazon review dataset
remains subject to its original source terms and is not redistributed here.

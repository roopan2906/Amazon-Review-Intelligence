# DAX Measures — Amazon Review Intelligence Dashboard

Data source: `dataset/processed/sentiment_analyzed_reviews.csv`
(regenerate with `python main.py`). Create a calendar table from
`review_date` and relate it to the fact table on `review_date`.

```dax
Total Reviews = COUNTROWS(Reviews)

Average Rating = AVERAGEX(Reviews, Reviews[rating])

Positive Reviews = CALCULATE(COUNTROWS(Reviews), Reviews[sentiment_label] = "Positive")

Negative Reviews = CALCULATE(COUNTROWS(Reviews), Reviews[sentiment_label] = "Negative")

Neutral Reviews = CALCULATE(COUNTROWS(Reviews), Reviews[sentiment_label] = "Neutral")

Positive % = DIVIDE([Positive Reviews], [Total Reviews], 0)

Negative % = DIVIDE([Negative Reviews], [Total Reviews], 0)

Neutral % = DIVIDE([Neutral Reviews], [Total Reviews], 0)

Avg Compound Score = AVERAGEX(Reviews, Reviews[compound_score])

Avg Positive Score = AVERAGEX(Reviews, Reviews[positive_score])

Avg Negative Score = AVERAGEX(Reviews, Reviews[negative_score])

Satisfaction Index = DIVIDE([Positive Reviews] - [Negative Reviews], [Total Reviews], 0)

-- Product / brand rankings (use in Top-N visuals with a Top-N filter)
Product Review Count = COUNTROWS(Reviews)
Brand Review Count = COUNTROWS(Reviews)

-- Monthly trend helpers (requires the calendar table)
Monthly Reviews = CALCULATE([Total Reviews], DATESMTD(Calendar[Date]))
Monthly Avg Compound = CALCULATE([Avg Compound Score], DATESMTD(Calendar[Date]))
```

Format `Positive %`, `Negative %`, `Neutral %` and `Satisfaction Index` as
percentages; `Average Rating` and scores to two decimals.

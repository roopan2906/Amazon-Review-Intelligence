# Raw dataset

Place the raw Amazon review CSV file in this folder (e.g. `amazon_reviews.csv`),
then run `python main.py` from the repository root. The loader automatically
picks up the first CSV/JSON file found here, or use `python main.py --raw <path>`.

## Dataset used for the published results

- **Source dataset:** Datafiniti *Amazon Consumer Reviews of Amazon Products*
  (originally distributed via Kaggle as
  `datafiniti/consumer-reviews-of-amazon-products`, file `1429_1.csv`).
- **Mirror used here:** `AmazonReviews.csv` (15,000 rows) from the public
  GitHub repository
  [Anrighe/Gestione-Informazione-2022-2023](https://github.com/Anrighe/Gestione-Informazione-2022-2023)
  (`https://github.com/Anrighe/Gestione-Informazione-2022-2023/blob/main/AmazonReviews.csv`).
- **Rows in file:** 15,000 (14,996 parseable; 4 malformed lines are skipped
  by the tolerant CSV parser and counted in the loader log).
- **Columns:** product name (`name`), ASIN (`asins`), brand, categories,
  review date, rating (`reviews.rating`), review text (`reviews.text`),
  review title, reviewer name, helpful votes, and related metadata.
- **Licence / redistribution:** the raw file is **not** committed to this
  repository (see `.gitignore`). Download it from the mirror above or from
  Kaggle and respect the original dataset terms. No reviews were fabricated
  or scraped by this project.

## Alternative datasets

The loader maps several known schemas onto a canonical schema
(`product_name`, `brand`, `rating`, `review_text`, `review_title`,
`review_date`, ...), so the Amazon Fine Food Reviews CSV, McAuley-Lab
Amazon Reviews JSON/JSON.GZ, or a Vine export can be dropped in instead.
At minimum a review-text column and a 1–5 rating column are required.

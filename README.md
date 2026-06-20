# Amazon Review Classifier

This project analyzes Amazon review text using a reproducible, research-guided workflow.

## Data

The project uses the 2023 Amazon Reviews corpus from McAuley Lab at UC San Diego:

- https://amazon-reviews-2023.github.io/
- Data source: `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories`

The code defaults to sampling from the official 2023 review categories in a balanced way so the project can be run consistently from start to finish.

## Approach

The modeling strategy is intentionally interpretable:

1. Run exploratory data analysis on the raw review data.
2. Build a TF-IDF baseline for text classification.
3. Replace hard fake-vs-real labeling with a suspicion score.
4. Tune the suspicion heuristic using cues described in scholarly research on how consumers judge review veracity.

The suspicion score is not meant to prove a review is fake. Instead, it ranks reviews by how unusual, promotional, repetitive, or weakly supported they appear.

## Heuristic Features

The suspicion model uses features inspired by the paper on consumer judgment of online review veracity, including:

- rating and text mismatch
- lack of specific or verifiable details
- repeated phrasing or templated language
- excessive emotional tone
- short, generic wording
- reviewer-name irregularities when available

These cues are combined into an interpretable score that can be sorted and summarized.

## Repository Contents

- `amazon_review_eda.py` - EDA and visualization workflow
- `amazon_review_model.py` - TF-IDF baseline model
- `amazon_review_suspicion.py` - heuristic suspicion scoring
- `amazon_review_data.py` - shared 2023 dataset loader
- `tests/` - unit tests for the pipeline
- `eda_outputs/` - EDA figures
- `suspicion_outputs_500k_paper/` - paper-backed suspicion results and charts

## Running the Project

Typical commands:

```bash
python amazon_review_eda.py
python amazon_review_model.py
python amazon_review_suspicion.py
```

Optional:

```bash
python amazon_review_suspicion.py --sample-size 500000 --output-dir suspicion_outputs_500k_paper
```

## Notes

- The project is designed to be reproducible and straightforward.
- Balanced sampling across categories is used by default.
- Older pre-paper suspicion outputs are intentionally excluded from the repository snapshot.

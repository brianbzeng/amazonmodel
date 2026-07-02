# Amazon Review Suspicion Audit

This project analyzes Amazon reviews with an interpretable suspicion score and a second-pass LLM audit. The goal is not to prove that a review is fake. The goal is to prioritize reviews that deserve human review because they are generic, inconsistent, repetitive, unusually promotional, or weakly supported by the text.

## Data Source

The project uses the 2023 Amazon Reviews dataset from McAuley Lab at UC San Diego:

- Dataset page: https://amazon-reviews-2023.github.io/
- Review files: `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories`

The loader can sample across all available 2023 review categories. Local raw data is intentionally ignored by git because the dataset is large and should be downloaded or streamed when needed.

## Project Path

The project moved through these stages:

1. EDA on raw Amazon review text, ratings, helpfulness, review length, common words, and word clouds.
2. A TF-IDF baseline for traditional text classification.
3. A shift away from hard fake-vs-real labels toward a suspicion score, because there is no verified ground-truth fake-review label.
4. A paper-inspired heuristic model using interpretable review signals.
5. A blinded LLM audit layer that reviews the same sampled records without seeing the heuristic score or label.
6. Prompt experiments to calibrate the LLM audit from broad binary detection toward more useful severity triage.

The final framing is a human-review triage system. `high` does not mean "fake"; it means "review this first."

## Main Decisions

The first major decision was to keep the heuristic model interpretable. Instead of a black-box fraud classifier, the project computes features such as rating-text mismatch, lack of detail, repeated wording, emotional intensity, short generic language, and reviewer-name irregularity when available.

The second major decision was to use the LLM after the heuristic model, not before it. The LLM receives a blinded sample of reviews and returns its own suspicion level. This makes the LLM an audit layer that can agree, disagree, or expose weaknesses in the heuristic.

The third major decision was to optimize for useful human review rather than perfect exact match. Binary agreement (`low` vs `needs review`) mattered more than exact three-class agreement, because `medium` and `high` are both useful review queues.

The final prompt style is `high_recall`. It keeps the strong binary behavior of the earlier prompts while making the LLM less reluctant to use `high` for the highest-priority manual review cases.

## Repository Contents

- `amazon_review_data.py` - 2023 Amazon Reviews loader and schema normalization
- `amazon_review_eda.py` - EDA and visualization workflow
- `amazon_review_model.py` - TF-IDF baseline model
- `amazon_review_suspicion.py` - interpretable suspicion scoring
- `amazon_review_llm_audit.py` - blinded LLM audit, prompt experiments, and agreement metrics
- `tests/` - unit tests for data loading, scoring, modeling, and LLM audit utilities
- `eda_outputs/` - presentation-ready EDA figures

Generated audit outputs such as `llm_outputs*/`, `suspicion_outputs*/`, raw datasets, cache files, and API keys are ignored by git.

## Reproducibility

The audit sample is controlled by `--random-state`. Change that value to randomize which reviews are audited.

The final 900-review audit we worked with used:

```powershell
# Reproducibility note: this is the seed/state used for the final run discussed in the project.
--random-state 42
```

Other important final-run settings:

```powershell
--sample-size 100000
--per-level 300
--batch-size 10
--prompt-style high_recall
--temperature 0
--max-tokens 4096
--model openai/gpt-oss-120b
```

Together, `--per-level 300` creates a balanced audit sample of `900` reviews: `300 low`, `300 medium`, and `300 high` according to the heuristic labels.

## Setup

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Set an API key for the LLM audit. For Pioneer AI:

```powershell
$env:PIONEER_API_KEY="your_pioneer_key_here"
```

Do not commit real API keys.

## Run EDA

```powershell
python amazon_review_eda.py
```

The EDA script writes visual outputs to `eda_outputs/`.

## Run the TF-IDF Baseline

```powershell
python amazon_review_model.py
```

This is useful as a traditional NLP baseline, but the final project emphasis is the interpretable suspicion score plus LLM audit.

## Run Heuristic Scoring

```powershell
python amazon_review_suspicion.py --sample-size 50000 --output-dir suspicion_outputs
```

This creates score distributions, level CSVs, and explanation tables locally. These files are generated artifacts and are ignored by git.

## Run the Final LLM Audit

The command below reproduces the final audit configuration we used, except it writes a fresh output folder:

```powershell
python amazon_review_llm_audit.py --api-key-env PIONEER_API_KEY --api-base-url "https://api.pioneer.ai/v1" --model openai/gpt-oss-120b --sample-size 100000 --per-level 300 --random-state 42 --batch-size 10 --max-workers 20 --request-delay-seconds 0 --temperature 0 --max-tokens 4096 --prompt-style high_recall --output-dir llm_outputs_pioneer_high_recall_900
```

To audit a different sample, change:

```powershell
--random-state 42
```

For example:

```powershell
--random-state 123
```

Use a new `--output-dir` for each experiment. The audit script writes `llm_run_config.json` and stops if an existing folder has a different run configuration.

## Output Files

Each LLM audit folder contains:

- `blinded_llm_sample.csv` - review evidence sent to the LLM
- `heuristic_sample_with_labels.csv` - same sample with heuristic scores and labels
- `llm_audit_results.csv` - raw LLM labels, scores, reasons, and evidence quotes
- `llm_heuristic_comparison.csv` - merged heuristic and LLM judgments
- `llm_disagreement_cases.csv` - highest-disagreement examples for manual inspection
- `llm_agreement_summary.json` - exact match, adjacent match, binary review match, top-risk overlap, and confusion matrix

## Final Interpretation

The strongest result came from the `high_recall` prompt. It kept binary `needs review` agreement strong while improving the LLM's willingness to assign `high` to reviews that are highest priority for manual review.

Manual inspection showed an important limitation: some high-suspicion reviews are probably genuine. The model is detecting textual risk signals, not proving deception. That makes the safest final interpretation:

> The system is a review triage assistant. It helps surface reviews that deserve human inspection, especially one-word, emoji-only, generic, contradictory, repetitive, or templated reviews. It should not be used as an automatic fake-review detector.

## Tests

Run the test suite:

```powershell
python -m unittest discover tests
```

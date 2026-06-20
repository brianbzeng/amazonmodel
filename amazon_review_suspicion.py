from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

from amazon_review_data import (
    DEFAULT_2023_REVIEW_SOURCE,
    load_balanced_category_dataframe,
    load_review_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SAMPLE_SIZE = 50_000
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "suspicion_outputs"
DEFAULT_DATA_PATH = DEFAULT_2023_REVIEW_SOURCE

WORD_RE = re.compile(r"[A-Za-z']+")
SENTENCE_RE = re.compile(r"[.!?]+")

POSITIVE_WORDS = {
    "amazing",
    "awesome",
    "beautiful",
    "best",
    "clean",
    "easy",
    "excellent",
    "fantastic",
    "fit",
    "fits",
    "good",
    "great",
    "happy",
    "impressed",
    "love",
    "loved",
    "nice",
    "perfect",
    "pleased",
    "recommend",
    "reliable",
    "solid",
    "strong",
    "superb",
    "terrific",
    "useful",
    "wonderful",
    "worth",
    "works",
    "working",
}

NEGATIVE_WORDS = {
    "awful",
    "bad",
    "broken",
    "cheap",
    "damaged",
    "defective",
    "disappointed",
    "disappointing",
    "fake",
    "flimsy",
    "fragile",
    "hate",
    "hated",
    "issue",
    "issues",
    "junk",
    "missing",
    "noisy",
    "poor",
    "problem",
    "problems",
    "refund",
    "returned",
    "return",
    "scam",
    "terrible",
    "useless",
    "weak",
    "worst",
}


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def _normalize(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return _clamp((value - low) / (high - low))


def _tokenize(text: str) -> list[str]:
    return WORD_RE.findall(str(text).lower())


def _rating_polarity(rating: float | int | None) -> float:
    if rating is None or pd.isna(rating):
        return 0.0

    try:
        rating_value = float(rating)
    except (TypeError, ValueError):
        return 0.0

    polarity_map = {
        1.0: -1.0,
        2.0: -0.5,
        3.0: 0.0,
        4.0: 0.5,
        5.0: 1.0,
    }
    rounded = round(rating_value)
    return polarity_map.get(float(rounded), 0.0)


def _reviewer_name_suspicion(name: str | None) -> float:
    if name is None:
        return 0.0

    raw_name = str(name).strip()
    if not raw_name:
        return 0.0

    letters = [char.lower() for char in raw_name if char.isalpha()]
    if not letters:
        return 0.0

    vowel_count = sum(char in "aeiou" for char in letters)
    vowel_ratio = vowel_count / len(letters)
    consonant_run = max(
        (len(match.group(0)) for match in re.finditer(r"[bcdfghjklmnpqrstvwxyz]{4,}", "".join(letters))),
        default=0,
    )
    keyboardish = _normalize(consonant_run, 4, 10)
    low_pronounceability = _clamp(1.0 - (vowel_ratio * 2.0))

    return _clamp(0.65 * low_pronounceability + 0.35 * keyboardish)


def extract_review_features(
    text: str,
    rating: float | int | None = None,
    reviewer_name: str | None = None,
) -> dict[str, float]:
    raw_text = "" if text is None else str(text)
    tokens = _tokenize(raw_text)
    lower_text = raw_text.lower()

    word_count = len(tokens)
    unique_count = len(set(tokens))
    repeated_word_ratio = 0.0 if word_count == 0 else 1.0 - (unique_count / word_count)
    consecutive_repeat_count = sum(1 for previous, current in zip(tokens, tokens[1:]) if previous == current)
    consecutive_repeat_ratio = 0.0 if word_count <= 1 else consecutive_repeat_count / (word_count - 1)
    avg_word_length = 0.0 if word_count == 0 else sum(len(token) for token in tokens) / word_count
    sentence_count = max(1, len(SENTENCE_RE.findall(raw_text)) or 1)
    exclamation_count = raw_text.count("!")
    question_count = raw_text.count("?")
    ellipsis_count = raw_text.count("...")
    digit_count = sum(character.isdigit() for character in raw_text)
    uppercase_words = sum(1 for token in re.findall(r"\b[A-Z]{2,}\b", raw_text))
    long_word_count = sum(1 for token in tokens if len(token) >= 8)
    hyphenated_count = raw_text.count("-")

    positive_count = sum(1 for token in tokens if token in POSITIVE_WORDS)
    negative_count = sum(1 for token in tokens if token in NEGATIVE_WORDS)
    positive_ratio = 0.0 if word_count == 0 else positive_count / word_count
    negative_ratio = 0.0 if word_count == 0 else negative_count / word_count
    sentiment_extremeness = abs(positive_ratio - negative_ratio)
    text_polarity = positive_ratio - negative_ratio
    rating_polarity = _rating_polarity(rating)
    rating_mismatch_score = _clamp(abs(rating_polarity - text_polarity) / 2.0)

    short_length_score = _clamp((25 - word_count) / 25) if word_count < 25 else 0.0
    length_extremeness = short_length_score

    verifiability_score = _clamp(
        0.45 * _normalize(digit_count, 1, 5)
        + 0.25 * _normalize(hyphenated_count, 1, 3)
        + 0.15 * _normalize(sentence_count, 1, 6)
        + 0.15 * _normalize(long_word_count, 1, max(2, word_count))
    )
    specificity_score = verifiability_score

    punctuation_intensity = _clamp(
        0.5 * _normalize(exclamation_count, 1, 4)
        + 0.2 * _normalize(question_count, 1, 3)
        + 0.3 * _normalize(ellipsis_count, 1, 2)
    )

    caps_intensity = _normalize(uppercase_words, 1, 4)
    emotion_intensity = _clamp(
        0.45 * punctuation_intensity + 0.30 * caps_intensity + 0.25 * sentiment_extremeness
    )
    hype_density = _clamp(0.5 * positive_ratio + 0.5 * consecutive_repeat_ratio)
    reviewer_name_suspicion = _reviewer_name_suspicion(reviewer_name)

    suspicion_score = _clamp(
        0.28 * rating_mismatch_score
        + 0.23 * (1.0 - verifiability_score)
        + 0.17 * consecutive_repeat_ratio
        + 0.14 * emotion_intensity
        + 0.10 * length_extremeness
        + 0.05 * reviewer_name_suspicion
        + 0.03 * hype_density
    )

    return {
        "word_count": float(word_count),
        "unique_word_ratio": 0.0 if word_count == 0 else unique_count / word_count,
        "repeated_word_ratio": repeated_word_ratio,
        "consecutive_repeat_ratio": consecutive_repeat_ratio,
        "avg_word_length": avg_word_length,
        "sentence_count": float(sentence_count),
        "exclamation_count": float(exclamation_count),
        "question_count": float(question_count),
        "ellipsis_count": float(ellipsis_count),
        "digit_count": float(digit_count),
        "uppercase_word_count": float(uppercase_words),
        "long_word_count": float(long_word_count),
        "hyphenated_count": float(hyphenated_count),
        "positive_ratio": positive_ratio,
        "negative_ratio": negative_ratio,
        "sentiment_extremeness": sentiment_extremeness,
        "text_polarity": text_polarity,
        "rating_polarity": rating_polarity,
        "rating_mismatch_score": rating_mismatch_score,
        "length_extremeness": length_extremeness,
        "verifiability_score": verifiability_score,
        "specificity_score": specificity_score,
        "punctuation_intensity": punctuation_intensity,
        "caps_intensity": caps_intensity,
        "emotion_intensity": emotion_intensity,
        "hype_density": hype_density,
        "reviewer_name_suspicion": reviewer_name_suspicion,
        "suspicion_score": suspicion_score,
        "genuine_score": 1.0 - suspicion_score,
    }


def compute_suspicion_score(
    text: str,
    rating: float | int | None = None,
    reviewer_name: str | None = None,
) -> float:
    return extract_review_features(text, rating=rating, reviewer_name=reviewer_name)["suspicion_score"]


def suspicion_level(score: float) -> str:
    if score < 0.33:
        return "low"
    if score < 0.66:
        return "medium"
    return "high"


def assign_relative_suspicion_levels(
    df: pd.DataFrame,
    score_column: str = "suspicion_score",
    level_column: str = "suspicion_level",
    percentile_column: str = "suspicion_percentile",
    medium_cutoff: float = 0.75,
    high_cutoff: float = 0.95,
) -> pd.DataFrame:
    if score_column not in df.columns:
        raise KeyError(f"Missing required score column: {score_column}")

    scored = df.copy()
    scored[percentile_column] = scored[score_column].rank(pct=True, method="average")
    scored[level_column] = np.select(
        [
            scored[percentile_column] >= high_cutoff,
            scored[percentile_column] >= medium_cutoff,
        ],
        ["high", "medium"],
        default="low",
    )
    return scored


def add_suspicion_scores(df: pd.DataFrame, text_column: str = "reviewText") -> pd.DataFrame:
    if text_column not in df.columns:
        raise KeyError(f"Missing required text column: {text_column}")

    scored = df.copy()
    rating_series = scored["overall"] if "overall" in scored.columns else pd.Series([None] * len(scored), index=scored.index)
    reviewer_series = scored["reviewerName"] if "reviewerName" in scored.columns else pd.Series([None] * len(scored), index=scored.index)
    feature_rows = pd.Series(
        (
            extract_review_features(text, rating=rating, reviewer_name=reviewer_name)
            for text, rating, reviewer_name in zip(scored[text_column].fillna("").astype(str), rating_series, reviewer_series)
        ),
        index=scored.index,
    )
    features_df = pd.DataFrame(feature_rows.tolist(), index=scored.index)
    scored = pd.concat([scored, features_df], axis=1)
    scored["suspicion_level"] = scored["suspicion_score"].map(suspicion_level)
    return scored


def build_suspicion_distribution_summary(
    df: pd.DataFrame,
    level_column: str = "suspicion_level",
    level_order: list[str] | tuple[str, ...] = ("low", "medium", "high"),
) -> dict[str, object]:
    if level_column not in df.columns:
        raise KeyError(f"Missing required suspicion label column: {level_column}")

    counts = df[level_column].value_counts().reindex(level_order, fill_value=0)
    total = float(counts.sum())
    percentages = {
        level: (0.0 if total == 0 else (count / total) * 100.0)
        for level, count in counts.items()
    }
    labels = {
        level: f"{int(count)}\n{percentages[level]:.1f}%"
        for level, count in counts.items()
    }
    return {
        "counts": counts.to_dict(),
        "percentages": percentages,
        "labels": labels,
        "level_order": list(level_order),
    }


def _compose_suspicion_reason(row: pd.Series) -> str:
    reasons: list[str] = []

    if row.get("rating_mismatch_score", 0.0) >= 0.35:
        reasons.append("rating/text mismatch")
    if row.get("verifiability_score", 1.0) <= 0.35:
        reasons.append("low verifiability")
    if row.get("consecutive_repeat_ratio", 0.0) >= 0.08:
        reasons.append("repeated phrasing")
    if row.get("emotion_intensity", 0.0) >= 0.45:
        reasons.append("emphatic tone")
    if row.get("word_count", 999.0) <= 20:
        reasons.append("very short")
    if row.get("reviewer_name_suspicion", 0.0) >= 0.5:
        reasons.append("odd reviewer name")
    if row.get("hype_density", 0.0) >= 0.2:
        reasons.append("hype-heavy wording")

    if not reasons:
        return "moderate suspicion cues"

    return "; ".join(reasons[:3])


def build_suspicion_explanation_table(
    df: pd.DataFrame,
    top_n: int = 10,
    text_column: str = "reviewText",
    score_column: str = "suspicion_score",
    level_column: str = "suspicion_level",
) -> pd.DataFrame:
    required_columns = {text_column, score_column, level_column}
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise KeyError(f"Missing required columns: {', '.join(missing_columns)}")

    ranked = df.sort_values(score_column, ascending=False).head(top_n).copy()
    ranked.insert(0, "rank", range(1, len(ranked) + 1))

    explanation_columns = [
        "rank",
        score_column,
        level_column,
        "overall",
        "word_count",
        "rating_mismatch_score",
        "verifiability_score",
        "consecutive_repeat_ratio",
        "emotion_intensity",
        "reviewer_name_suspicion",
        "hype_density",
    ]
    available_columns = [column for column in explanation_columns if column in ranked.columns]
    table = ranked[available_columns + [text_column]].copy()
    table["why_flagged"] = table.apply(_compose_suspicion_reason, axis=1)
    table["review_excerpt"] = table[text_column].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.slice(0, 160)

    preferred_order = [
        "rank",
        score_column,
        level_column,
        "overall",
        "word_count",
        "rating_mismatch_score",
        "verifiability_score",
        "consecutive_repeat_ratio",
        "emotion_intensity",
        "reviewer_name_suspicion",
        "hype_density",
        "why_flagged",
        "review_excerpt",
    ]
    ordered_columns = [column for column in preferred_order if column in table.columns]
    return table[ordered_columns]


def export_suspicion_artifacts(
    df: pd.DataFrame,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    score_column: str = "suspicion_score",
    level_column: str = "suspicion_level",
    top_n_explanations: int = 15,
) -> dict[str, object]:
    if score_column not in df.columns and level_column not in df.columns:
        raise KeyError(f"Missing required suspicion score or label column: {score_column}/{level_column}")

    output_dir.mkdir(parents=True, exist_ok=True)

    if score_column in df.columns:
        scored = assign_relative_suspicion_levels(df, score_column=score_column, level_column=level_column)
    else:
        scored = df.copy()

    summary = build_suspicion_distribution_summary(scored, level_column=level_column)
    level_order = summary["level_order"]
    counts = pd.Series(summary["counts"])

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    colors = ["#55A868", "#E39C38", "#C44E52"]
    bars = ax.bar(level_order, [summary["counts"][level] for level in level_order], color=colors, width=0.65)
    ax.set_title("Suspicion Label Distribution", pad=14, weight="bold")
    ax.set_xlabel("Suspicion Level")
    ax.set_ylabel("Review Count")
    ax.grid(axis="y", alpha=0.25)
    sns.despine(ax=ax)
    ax.bar_label(bars, labels=[summary["labels"][level] for level in level_order], padding=3, fontsize=11)
    plt.tight_layout()

    chart_path = output_dir / "suspicion_label_distribution.png"
    fig.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    csv_paths: dict[str, Path] = {}
    for level in level_order:
        subset = scored[scored[level_column] == level].copy()
        if score_column in subset.columns:
            subset = subset.sort_values(score_column, ascending=False)
        csv_path = output_dir / f"{level}_suspicion_reviews.csv"
        subset.to_csv(csv_path, index=False)
        csv_paths[level] = csv_path

    explanation_table = build_suspicion_explanation_table(
        scored,
        top_n=top_n_explanations,
        score_column=score_column,
        level_column=level_column,
    )
    explanation_path = output_dir / "top_suspicion_explanations.csv"
    explanation_table.to_csv(explanation_path, index=False)

    return {
        "chart_path": chart_path,
        "csv_paths": csv_paths,
        "explanation_path": explanation_path,
        "counts": summary["counts"],
        "percentages": summary["percentages"],
    }


def _load_jsonl_sample(path: Path | str, sample_size: int = DEFAULT_SAMPLE_SIZE) -> pd.DataFrame:
    return load_review_dataframe(path, sample_size=sample_size)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score review suspicion using stylometric heuristics")
    parser.add_argument("--data-path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--categories", type=str, default="all")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-n-explanations", type=int, default=15)
    args = parser.parse_args()

    if args.categories:
        df = load_balanced_category_dataframe(
            args.categories,
            sample_size=args.sample_size,
            sample_method="head",
        )
    else:
        df = _load_jsonl_sample(args.data_path, sample_size=args.sample_size)
    scored = add_suspicion_scores(df)
    artifacts = export_suspicion_artifacts(
        scored,
        output_dir=args.output_dir,
        top_n_explanations=args.top_n_explanations,
    )

    print(scored[["suspicion_score", "suspicion_level"]].head())
    print(artifacts["counts"])
    print(f"Saved explanation table to: {artifacts['explanation_path']}")
    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()

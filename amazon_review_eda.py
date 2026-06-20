from __future__ import annotations

import argparse
import hashlib
import re
import sqlite3
from collections import Counter
from itertools import islice
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from wordcloud import WordCloud

from amazon_review_data import (
    DEFAULT_2023_REVIEW_SOURCE,
    iter_json_records,
    load_balanced_category_dataframe,
    load_review_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SAMPLE_SIZE = 50_000
DEFAULT_PLOT_DIR = PROJECT_ROOT / "eda_outputs"
DATA_PATH = DEFAULT_2023_REVIEW_SOURCE
PRIMARY_COLOR = "#4C72B0"
SECONDARY_COLOR = "#55A868"
ACCENT_COLOR = "#C44E52"
TEXT_COLOR = "#1F2A44"
GRID_COLOR = "#D9E1E8"

WORD_RE = re.compile(r"[a-z']+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<[^>]+>")
NON_WORD_RE = re.compile(r"[^a-z'\s]")

# Keep negations because they are useful for sentiment and deception signals.
VISUAL_STOPWORDS = set(ENGLISH_STOP_WORDS) - {"no", "not", "nor", "never"}


def set_plot_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        context="talk",
        palette="colorblind",
        rc={
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.titlecolor": TEXT_COLOR,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "font.size": 12,
            "axes.titlesize": 22,
            "axes.labelsize": 16,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 12,
            "legend.title_fontsize": 12,
        },
    )


def finalize_plot(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, pad=14, weight="bold")
    ax.set_xlabel(xlabel, labelpad=10)
    ax.set_ylabel(ylabel, labelpad=10)
    ax.grid(axis="y", alpha=0.25)
    sns.despine(ax=ax)


def head_sample(path: Path, sample_size: int) -> list[dict]:
    return list(islice(iter_json_records(path), sample_size))


def reservoir_sample(path: Path, sample_size: int, seed: int = 100) -> list[dict]:
    return load_review_dataframe(path, sample_size=sample_size, sample_method="reservoir").to_dict("records")


def dataframe_from_sample(path: Path, sample_size: int, sample_method: str = "head") -> pd.DataFrame:
    return load_review_dataframe(path, sample_size=sample_size, sample_method=sample_method)


def clean_text_for_counts(text: str) -> str:
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = NON_WORD_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_for_counts(text: str) -> list[str]:
    cleaned = clean_text_for_counts(text)
    return [token for token in WORD_RE.findall(cleaned) if token not in VISUAL_STOPWORDS]


def series_word_counts(text_series: pd.Series) -> Counter:
    counter: Counter = Counter()
    for text in text_series.fillna(""):
        counter.update(tokenize_for_counts(text))
    return counter


def print_basic_eda(df: pd.DataFrame, label: str) -> None:
    print(f"\n=== {label} ===")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")

    if "overall" in df.columns:
        print("\nRating distribution:")
        ratings = pd.to_numeric(df["overall"], errors="coerce")
        print(ratings.value_counts(dropna=False).sort_index())

    if "reviewText" in df.columns:
        text = df["reviewText"].fillna("").astype(str)
        lengths = text.str.len()
        word_counts = text.str.split().str.len()
        print("\nReview text length summary:")
        print(lengths.describe())
        print("\nReview word count summary:")
        print(word_counts.describe())
        print(f"\nEmpty review text rows: {(text.str.strip() == '').sum():,}")
        print(f"Exact duplicate reviewText rows: {text.duplicated().sum():,}")

    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    if not missing.empty:
        print("\nMissing values:")
        print(missing)


def plot_rating_distribution(df: pd.DataFrame, output_path: Path) -> None:
    if "overall" not in df.columns:
        return

    ratings = pd.to_numeric(df["overall"], errors="coerce")
    rating_counts = ratings.value_counts(dropna=False).sort_index().reset_index()
    rating_counts.columns = ["overall", "count"]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(
        data=rating_counts,
        x="overall",
        y="count",
        color=PRIMARY_COLOR,
        ax=ax,
    )
    finalize_plot(ax, "Amazon Review Rating Distribution", "Star Rating", "Review Count")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_top_words(word_counts: Counter, output_path: Path, top_n: int = 25) -> None:
    top_items = word_counts.most_common(top_n)
    if not top_items:
        return

    words = [word for word, _ in top_items]
    counts = [count for _, count in top_items]

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.barplot(x=counts, y=words, color=SECONDARY_COLOR, ax=ax)
    finalize_plot(ax, f"Top {top_n} Common Words", "Frequency", "Word")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_review_length_distribution(df: pd.DataFrame, output_path: Path) -> None:
    if "reviewText" not in df.columns:
        return

    text = df["reviewText"].fillna("").astype(str)
    lengths = text.str.split().str.len()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.histplot(lengths, bins=40, color=PRIMARY_COLOR, ax=ax, edgecolor="white")
    finalize_plot(ax, "Review Length Distribution", "Words per Review", "Number of Reviews")
    ax.set_xlim(left=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_review_length_by_rating(df: pd.DataFrame, output_path: Path) -> None:
    if "reviewText" not in df.columns or "overall" not in df.columns:
        return

    plot_df = df[["overall", "reviewText"]].copy()
    plot_df["overall"] = pd.to_numeric(plot_df["overall"], errors="coerce")
    plot_df["word_count"] = plot_df["reviewText"].fillna("").astype(str).str.split().str.len()
    plot_df = plot_df.dropna(subset=["overall"])

    fig, ax = plt.subplots(figsize=(10, 5.8))
    sns.boxplot(
        data=plot_df,
        x="overall",
        y="word_count",
        color=PRIMARY_COLOR,
        showfliers=False,
        ax=ax,
    )
    finalize_plot(ax, "Review Length by Star Rating", "Star Rating", "Words per Review")
    ax.set_yscale("log")
    ax.set_ylabel("Words per Review (log scale)")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_helpfulness_ratio(df: pd.DataFrame, output_path: Path) -> None:
    if "helpful" not in df.columns:
        return

    ratios = []
    for value in df["helpful"]:
        if value is None or (not isinstance(value, (list, tuple)) and pd.isna(value)):
            ratios.append(0.0)
            continue
        if isinstance(value, (list, tuple)) and len(value) == 2:
            helpful, total = value
            total = float(total) if total else 0.0
            helpful = float(helpful) if helpful is not None else 0.0
            ratios.append(helpful / total if total > 0 else 0.0)
        else:
            ratios.append(0.0)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.histplot(ratios, bins=40, color=ACCENT_COLOR, ax=ax, edgecolor="white")
    finalize_plot(ax, "Helpfulness Ratio Distribution", "Helpful Votes / Total Votes", "Number of Reviews")
    ax.set_xlim(0, 1)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_wordcloud(word_counts: Counter, output_path: Path) -> None:
    if not word_counts:
        return

    cloud = WordCloud(
        width=1600,
        height=900,
        background_color="white",
        colormap="cividis",
        max_words=200,
    ).generate_from_frequencies(dict(word_counts))

    plt.figure(figsize=(16, 9))
    plt.imshow(cloud, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(output_path, dpi=200)
    plt.close()


def dedupe_jsonl(
    input_path: Path | str,
    output_path: Path,
    sqlite_path: Path,
    key_fields: tuple[str, ...] = (
        "reviewerID",
        "asin",
        "unixReviewTime",
        "overall",
        "summary",
        "reviewText",
    ),
) -> tuple[int, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(sqlite_path)
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS seen_hashes (hash TEXT PRIMARY KEY)")
        inserted = 0
        skipped = 0

        with output_path.open("w", encoding="utf-8") as sink:
            for idx, record in enumerate(iter_json_records(input_path), start=1):
                key = "\u241f".join(str(record.get(field, "")).strip() for field in key_fields)
                fingerprint = hashlib.sha1(key.encode("utf-8", errors="ignore")).hexdigest()

                try:
                    conn.execute("INSERT INTO seen_hashes(hash) VALUES (?)", (fingerprint,))
                    sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                    inserted += 1
                except sqlite3.IntegrityError:
                    skipped += 1

                if idx % 10_000 == 0:
                    conn.commit()

        conn.commit()
        return inserted, skipped
    finally:
        conn.close()


def main() -> None:
    set_plot_theme()

    parser = argparse.ArgumentParser(description="EDA and dedupe workflow for Amazon reviews")
    parser.add_argument("--data-path", type=str, default=DATA_PATH)
    parser.add_argument("--categories", type=str, default="all")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--sample-method", choices=("head", "reservoir"), default="head")
    parser.add_argument("--plot-dir", type=Path, default=DEFAULT_PLOT_DIR)
    parser.add_argument("--dedupe-output", type=Path, default=None)
    parser.add_argument("--dedupe-sqlite", type=Path, default=DEFAULT_PLOT_DIR / "dedupe_seen.sqlite")
    args = parser.parse_args()

    args.plot_dir.mkdir(parents=True, exist_ok=True)

    if args.categories:
        raw_df = load_balanced_category_dataframe(
            args.categories,
            sample_size=args.sample_size,
            sample_method=args.sample_method,
        )
    else:
        raw_df = dataframe_from_sample(
            args.data_path,
            sample_size=args.sample_size,
            sample_method=args.sample_method,
        )
    print_basic_eda(raw_df, "Raw Sample EDA")
    plot_rating_distribution(raw_df, args.plot_dir / "rating_distribution_raw_sample.png")
    plot_review_length_distribution(raw_df, args.plot_dir / "review_length_distribution_raw_sample.png")
    plot_review_length_by_rating(raw_df, args.plot_dir / "review_length_by_rating_raw_sample.png")
    plot_helpfulness_ratio(raw_df, args.plot_dir / "helpfulness_ratio_raw_sample.png")

    if args.dedupe_output is not None:
        dedupe_subset = [
            column
            for column in [
                "reviewerID",
                "asin",
                "unixReviewTime",
                "overall",
                "summary",
                "reviewText",
            ]
            if column in raw_df.columns
        ]
        deduped_df = raw_df.drop_duplicates(
            subset=dedupe_subset if dedupe_subset else None,
            keep="first",
        ).copy()
        args.dedupe_output.parent.mkdir(parents=True, exist_ok=True)
        deduped_df.to_json(args.dedupe_output, orient="records", lines=True, force_ascii=False)
        print(f"\nDeduped output written to: {args.dedupe_output}")
    else:
        deduped_df = raw_df.drop_duplicates(
            subset=[
                column
                for column in [
                    "reviewerID",
                    "asin",
                    "unixReviewTime",
                    "overall",
                    "summary",
                    "reviewText",
                ]
                if column in raw_df.columns
            ],
            keep="first",
        ).copy()
    print_basic_eda(deduped_df, "Deduped Sample EDA")
    plot_rating_distribution(deduped_df, args.plot_dir / "rating_distribution_deduped_sample.png")
    plot_review_length_distribution(deduped_df, args.plot_dir / "review_length_distribution_deduped_sample.png")
    plot_review_length_by_rating(deduped_df, args.plot_dir / "review_length_by_rating_deduped_sample.png")
    plot_helpfulness_ratio(deduped_df, args.plot_dir / "helpfulness_ratio_deduped_sample.png")

    if "reviewText" in deduped_df.columns:
        word_counts = series_word_counts(deduped_df["reviewText"])
        plot_top_words(word_counts, args.plot_dir / "top_words_bar_chart.png", top_n=25)
        plot_wordcloud(word_counts, args.plot_dir / "review_wordcloud.png")


if __name__ == "__main__":
    main()

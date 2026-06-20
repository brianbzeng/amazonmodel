from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from amazon_review_data import (
    DEFAULT_2023_REVIEW_SOURCE,
    load_balanced_category_dataframe,
    load_review_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SAMPLE_SIZE = 50_000
DEFAULT_DATA_PATH = DEFAULT_2023_REVIEW_SOURCE


def load_review_sample(path: Path | str, sample_size: int = DEFAULT_SAMPLE_SIZE, sample_method: str = "head") -> pd.DataFrame:
    return load_review_dataframe(path, sample_size=sample_size, sample_method=sample_method)


def load_review_sample_from_categories(
    categories: str | list[str] | tuple[str, ...],
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    sample_method: str = "head",
) -> pd.DataFrame:
    return load_balanced_category_dataframe(
        categories,
        sample_size=sample_size,
        sample_method=sample_method,
    )


def prepare_binary_review_frame(
    df: pd.DataFrame,
    text_column: str = "reviewText",
    rating_column: str = "overall",
    label_column: str = "label",
    positive_threshold: float = 4.0,
    negative_threshold: float = 2.0,
) -> pd.DataFrame:
    if text_column not in df.columns:
        raise KeyError(f"Missing required text column: {text_column}")
    if rating_column not in df.columns:
        raise KeyError(f"Missing required rating column: {rating_column}")

    prepared = df.copy()
    prepared[text_column] = prepared[text_column].fillna("").astype(str)
    prepared[rating_column] = pd.to_numeric(prepared[rating_column], errors="coerce")

    labels = pd.Series(pd.NA, index=prepared.index, dtype="Int64")
    labels.loc[prepared[rating_column] >= positive_threshold] = 1
    labels.loc[prepared[rating_column] <= negative_threshold] = 0
    prepared[label_column] = labels
    prepared = prepared.dropna(subset=[label_column]).copy()
    prepared[label_column] = prepared[label_column].astype(int)
    prepared = prepared[prepared[text_column].str.strip() != ""].copy()
    return prepared


def build_tfidf_pipeline(
    vectorizer_kind: str = "word",
    max_features: int | None = 50_000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 1,
    stop_words: str | list[str] | None = None,
) -> Pipeline:
    if vectorizer_kind == "char":
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=max_features,
            min_df=min_df,
        )
    else:
        vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            stop_words=stop_words,
        )

    classifier = LogisticRegression(
        max_iter=2_000,
        solver="liblinear",
        class_weight="balanced",
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


@dataclass
class BaselineResult:
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float


def train_tfidf_baseline(
    df: pd.DataFrame,
    text_column: str = "reviewText",
    label_column: str = "label",
    test_size: float = 0.2,
    random_state: int = 100,
    vectorizer_kind: str = "word",
    max_features: int | None = 50_000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 1,
    stop_words: str | list[str] | None = None,
) -> dict:
    if text_column not in df.columns:
        raise KeyError(f"Missing required text column: {text_column}")
    if label_column not in df.columns:
        raise KeyError(f"Missing required label column: {label_column}")

    model_df = df[[text_column, label_column]].dropna().copy()
    model_df[text_column] = model_df[text_column].fillna("").astype(str)
    model_df = model_df[model_df[text_column].str.strip() != ""].copy()

    X = model_df[text_column]
    y = model_df[label_column].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = build_tfidf_pipeline(
        vectorizer_kind=vectorizer_kind,
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        stop_words=stop_words,
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    metrics = BaselineResult(
        accuracy=accuracy_score(y_test, y_pred),
        precision_weighted=precision,
        recall_weighted=recall,
        f1_weighted=f1,
    )

    return {
        "pipeline": pipeline,
        "vectorizer": pipeline.named_steps["tfidf"],
        "classifier": pipeline.named_steps["clf"],
        "metrics": asdict(metrics),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a TF-IDF baseline for Amazon reviews")
    parser.add_argument("--data-path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--categories", type=str, default="all")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--sample-method", choices=("head", "reservoir"), default="head")
    parser.add_argument("--vectorizer-kind", choices=("word", "char"), default="word")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.categories:
        raw_df = load_review_sample_from_categories(
            args.categories,
            sample_size=args.sample_size,
            sample_method=args.sample_method,
        )
    else:
        raw_df = load_review_sample(
            args.data_path,
            sample_size=args.sample_size,
            sample_method=args.sample_method,
        )
    prepared = prepare_binary_review_frame(raw_df)
    result = train_tfidf_baseline(
        prepared,
        vectorizer_kind=args.vectorizer_kind,
        stop_words=None,
    )

    print("TF-IDF baseline metrics")
    for key, value in result["metrics"].items():
        print(f"{key}: {value:.4f}")
    print("\nClassification report:")
    print(result["classification_report"])

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump({"metrics": result["metrics"], "classification_report": result["classification_report"]}, handle, indent=2)


if __name__ == "__main__":
    main()

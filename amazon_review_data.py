from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Iterator

import pandas as pd
import requests


DEFAULT_2023_BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories"
DEFAULT_2023_REVIEW_CATEGORIES = (
    "All_Beauty",
    "Amazon_Fashion",
    "Appliances",
    "Arts_Crafts_and_Sewing",
    "Automotive",
    "Baby_Products",
    "Beauty_and_Personal_Care",
    "Books",
    "CDs_and_Vinyl",
    "Cell_Phones_and_Accessories",
    "Clothing_Shoes_and_Jewelry",
    "Digital_Music",
    "Electronics",
    "Gift_Cards",
    "Grocery_and_Gourmet_Food",
    "Handmade_Products",
    "Health_and_Household",
    "Health_and_Personal_Care",
    "Home_and_Kitchen",
    "Industrial_and_Scientific",
    "Kindle_Store",
    "Magazine_Subscriptions",
    "Movies_and_TV",
    "Musical_Instruments",
    "Office_Products",
    "Patio_Lawn_and_Garden",
    "Pet_Supplies",
    "Software",
    "Sports_and_Outdoors",
    "Subscription_Boxes",
    "Tools_and_Home_Improvement",
    "Toys_and_Games",
    "Unknown",
    "Video_Games",
)
DEFAULT_2023_REVIEW_CATEGORY = DEFAULT_2023_REVIEW_CATEGORIES[0]
DEFAULT_2023_REVIEW_SOURCE = f"{DEFAULT_2023_BASE_URL}/{DEFAULT_2023_REVIEW_CATEGORY}.jsonl.gz"


def is_url(source: str | Path) -> bool:
    return str(source).startswith(("http://", "https://"))


def category_source(category: str) -> str:
    cleaned = str(category).strip()
    if not cleaned:
        raise ValueError("Category name cannot be empty.")
    return f"{DEFAULT_2023_BASE_URL}/{cleaned}.jsonl.gz"


def parse_categories(categories: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if categories is None:
        return list(DEFAULT_2023_REVIEW_CATEGORIES)

    if isinstance(categories, str):
        if categories.strip().lower() == "all":
            return list(DEFAULT_2023_REVIEW_CATEGORIES)
        parts = [part.strip() for part in categories.split(",")]
    else:
        parts = [str(part).strip() for part in categories]

    cleaned = [part for part in parts if part]
    if not cleaned:
        raise ValueError("At least one category must be provided.")
    return cleaned


def iter_json_records(source: str | Path) -> Iterator[dict]:
    if is_url(source):
        with requests.get(str(source), stream=True, timeout=120) as response:
            response.raise_for_status()
            response.raw.decode_content = True
            with gzip.GzipFile(fileobj=response.raw) as handle:
                for raw_line in handle:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        return

    path = Path(source)
    if path.suffix == ".gz":
        handle = gzip.open(path, "rt", encoding="utf-8")
    else:
        handle = path.open("r", encoding="utf-8")

    with handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def head_sample(source: str | Path, sample_size: int) -> list[dict]:
    sample: list[dict] = []
    for record in iter_json_records(source):
        sample.append(record)
        if len(sample) >= sample_size:
            break
    return sample


def reservoir_sample(source: str | Path, sample_size: int, seed: int = 100) -> list[dict]:
    rng = random.Random(seed)
    sample: list[dict] = []

    for idx, record in enumerate(iter_json_records(source), start=1):
        if idx <= sample_size:
            sample.append(record)
            continue

        replace_idx = rng.randint(1, idx)
        if replace_idx <= sample_size:
            sample[replace_idx - 1] = record

    return sample


def split_balanced_sample_size(total_size: int, num_groups: int) -> list[int]:
    if total_size < 0:
        raise ValueError("sample_size must be non-negative")
    if num_groups <= 0:
        raise ValueError("num_groups must be positive")

    base = total_size // num_groups
    remainder = total_size % num_groups
    return [base + (1 if idx < remainder else 0) for idx in range(num_groups)]


def load_balanced_sources_dataframe(
    sources: str | Path | list[str | Path] | tuple[str | Path, ...],
    sample_size: int,
    sample_method: str = "head",
    seed: int = 100,
) -> pd.DataFrame:
    if isinstance(sources, (str, Path)):
        normalized_sources = [sources]
    else:
        normalized_sources = list(sources)

    if not normalized_sources:
        raise ValueError("At least one source must be provided.")

    source_sizes = split_balanced_sample_size(sample_size, len(normalized_sources))

    frames: list[pd.DataFrame] = []
    for source, source_size in zip(normalized_sources, source_sizes):
        if source_size == 0:
            continue

        frame = load_review_dataframe(source, sample_size=source_size, sample_method=sample_method)
        if not frame.empty:
            frame = frame.copy()
            frame["source_reference"] = str(source)
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    if seed is not None and sample_method == "reservoir" and len(combined) > 1:
        combined = combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return combined


def load_balanced_category_dataframe(
    categories: str | list[str] | tuple[str, ...],
    sample_size: int,
    sample_method: str = "head",
    seed: int = 100,
) -> pd.DataFrame:
    normalized_categories = parse_categories(categories)
    sources = [category_source(category) for category in normalized_categories]
    combined = load_balanced_sources_dataframe(
        sources,
        sample_size=sample_size,
        sample_method=sample_method,
        seed=seed,
    )
    if not combined.empty and "source_reference" in combined.columns:
        combined["source_category"] = (
            combined["source_reference"]
            .str.rsplit("/", n=1)
            .str[-1]
            .str.replace(".jsonl.gz", "", regex=False)
        )
    return combined


def load_review_dataframe(
    source: str | Path,
    sample_size: int,
    sample_method: str = "head",
) -> pd.DataFrame:
    if sample_method == "reservoir":
        records = reservoir_sample(source, sample_size=sample_size)
    else:
        records = head_sample(source, sample_size=sample_size)

    df = pd.DataFrame.from_records(records)
    if not df.empty:
        if "reviewText" not in df.columns:
            df["reviewText"] = df["text"].fillna("") if "text" in df.columns else ""
        else:
            df["reviewText"] = df["reviewText"].fillna("")
        if "summary" not in df.columns:
            df["summary"] = df["title"].fillna("") if "title" in df.columns else ""
        else:
            df["summary"] = df["summary"].fillna("")
        if "overall" not in df.columns and "rating" in df.columns:
            df["overall"] = df["rating"]
        if "helpful" not in df.columns and "helpful_vote" in df.columns:
            df["helpful"] = df["helpful_vote"]
    return df

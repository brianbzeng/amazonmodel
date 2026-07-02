import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from amazon_review_data import (
    category_source,
    load_balanced_sources_dataframe,
    load_review_dataframe,
    parse_categories,
    split_balanced_sample_size,
    DEFAULT_2023_REVIEW_CATEGORIES,
)


class TestAmazonReviewData(unittest.TestCase):
    def test_parse_categories_splits_comma_separated_values(self):
        self.assertEqual(
            parse_categories("Books, Electronics ,Home_and_Kitchen"),
            ["Books", "Electronics", "Home_and_Kitchen"],
        )
        self.assertEqual(parse_categories("all"), list(DEFAULT_2023_REVIEW_CATEGORIES))
        self.assertEqual(parse_categories(None), list(DEFAULT_2023_REVIEW_CATEGORIES))

    def test_split_balanced_sample_size_distributes_remainder(self):
        self.assertEqual(split_balanced_sample_size(10, 3), [4, 3, 3])
        self.assertEqual(split_balanced_sample_size(5, 5), [1, 1, 1, 1, 1])

    def test_category_source_builds_official_url(self):
        self.assertEqual(
            category_source("Books"),
            "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Books.jsonl.gz",
        )

    def test_load_balanced_sources_dataframe_uses_each_source(self):
        with TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            source_a = tmpdir_path / "a.jsonl.gz"
            source_b = tmpdir_path / "b.jsonl.gz"

            records_a = [
                {"reviewText": "alpha one", "summary": "a1", "overall": 5},
                {"reviewText": "alpha two", "summary": "a2", "overall": 4},
            ]
            records_b = [
                {"reviewText": "beta one", "summary": "b1", "overall": 2},
                {"reviewText": "beta two", "summary": "b2", "overall": 1},
            ]

            for path, records in [(source_a, records_a), (source_b, records_b)]:
                with gzip.open(path, "wt", encoding="utf-8") as handle:
                    for record in records:
                        handle.write(json.dumps(record) + "\n")

            df = load_balanced_sources_dataframe([source_a, source_b], sample_size=4, sample_method="head")

            self.assertEqual(len(df), 4)
            self.assertIn("source_reference", df.columns)
            self.assertIn("reviewText", df.columns)
            self.assertTrue(set(df["reviewText"]) >= {"alpha one", "alpha two", "beta one", "beta two"})

    def test_load_review_dataframe_fills_missing_text_columns(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "records.jsonl"
            with path.open("w", encoding="utf-8") as handle:
                handle.write(json.dumps({"overall": 5}) + "\n")

            df = load_review_dataframe(path, sample_size=1)

            self.assertEqual(df.loc[0, "reviewText"], "")
            self.assertEqual(df.loc[0, "summary"], "")

    def test_load_review_dataframe_normalizes_2023_column_names(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "records.jsonl"
            with path.open("w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "text": "This worked well on my dry skin for two weeks.",
                            "title": "Actually useful",
                            "rating": 4.0,
                            "helpful_vote": 3,
                        }
                    )
                    + "\n"
                )

            df = load_review_dataframe(path, sample_size=1)

            self.assertEqual(df.loc[0, "reviewText"], "This worked well on my dry skin for two weeks.")
            self.assertEqual(df.loc[0, "summary"], "Actually useful")
            self.assertEqual(df.loc[0, "overall"], 4.0)
            self.assertEqual(df.loc[0, "helpful"], 3)


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from amazon_review_suspicion import (
    add_suspicion_scores,
    build_suspicion_distribution_summary,
    build_suspicion_explanation_table,
    compute_suspicion_score,
    export_suspicion_artifacts,
    extract_review_features,
)


class TestAmazonReviewSuspicion(unittest.TestCase):
    def test_extract_review_features_counts_text_signals(self):
        features = extract_review_features(
            "Great great product!!! Works well and fits my cabinet 123.",
        )

        self.assertGreater(features["word_count"], 0)
        self.assertGreater(features["repeated_word_ratio"], 0)
        self.assertGreater(features["exclamation_count"], 0)
        self.assertGreater(features["digit_count"], 0)

    def test_compute_suspicion_score_prefers_generic_hype_text(self):
        genuine = (
            "I bought this to replace my old blender and it fits under the cabinet. "
            "The 2-speed setting is easy to clean and works well for smoothies."
        )
        suspicious = "Great product great product great product!!! Best ever!!! Love it!!!"

        genuine_score = compute_suspicion_score(genuine)
        suspicious_score = compute_suspicion_score(suspicious)

        self.assertGreater(suspicious_score, genuine_score)
        self.assertGreaterEqual(suspicious_score, 0.0)
        self.assertLessEqual(suspicious_score, 1.0)

    def test_compute_suspicion_score_penalizes_short_repetition_more_than_detailed_reviews(self):
        detailed = (
            "I used this knife for camping and everyday carry over the last six months. "
            "The blade has held up well, the handle feels solid, and the lockup is consistent. "
            "I like the weight, the clip placement, and the corrosion resistance."
        )
        repetitive = "good good good!!! best best best!!!"

        detailed_score = compute_suspicion_score(detailed)
        repetitive_score = compute_suspicion_score(repetitive)

        self.assertGreater(repetitive_score, detailed_score)

    def test_rating_mismatch_increases_suspicion(self):
        text = "This product broke after one use and I had to return it."

        aligned_score = compute_suspicion_score(text, rating=1)
        mismatched_score = compute_suspicion_score(text, rating=5)

        self.assertGreater(mismatched_score, aligned_score)

    def test_add_suspicion_scores_adds_expected_columns(self):
        df = pd.DataFrame(
            {
                "reviewText": [
                    "Great product great product great product!!!",
                    "Fits the shelf and the battery lasts 8 hours.",
                ],
                "overall": [5, 4],
            }
        )

        scored = add_suspicion_scores(df)

        self.assertIn("suspicion_score", scored.columns)
        self.assertIn("suspicion_level", scored.columns)
        self.assertEqual(len(scored), 2)
        self.assertIn(scored.loc[0, "suspicion_level"], {"low", "medium", "high"})
        self.assertIn("rating_mismatch_score", scored.columns)

    def test_export_suspicion_artifacts_writes_three_csvs_and_chart(self):
        df = pd.DataFrame(
            {
                "reviewText": [
                    "Specific details with a model number 123 and shelf fit.",
                    "Nice and simple review with calm wording.",
                    "Great great great product!!! Best ever!!!",
                ],
                "overall": [4, 5, 5],
                "suspicion_level": ["low", "medium", "high"],
                "suspicion_score": [0.1, 0.5, 0.9],
            }
        )

        with TemporaryDirectory() as tmpdir:
            result = export_suspicion_artifacts(df, output_dir=Path(tmpdir))

            self.assertTrue(result["chart_path"].exists())
            self.assertEqual(set(result["csv_paths"].keys()), {"low", "medium", "high"})
            total_rows = 0
            for level, path in result["csv_paths"].items():
                self.assertTrue(path.exists())
                exported = pd.read_csv(path)
                self.assertTrue((exported["suspicion_level"] == level).all())
                total_rows += len(exported)
            self.assertEqual(total_rows, len(df))
            self.assertGreaterEqual(result["counts"]["high"], 1)
            self.assertTrue(result["explanation_path"].exists())
            explanation = pd.read_csv(result["explanation_path"])
            self.assertIn("why_flagged", explanation.columns)
            self.assertIn("review_excerpt", explanation.columns)

    def test_build_suspicion_distribution_summary_returns_counts_and_percentages(self):
        df = pd.DataFrame({"suspicion_level": ["low", "low", "medium", "high"]})

        summary = build_suspicion_distribution_summary(df)

        self.assertEqual(summary["counts"], {"low": 2, "medium": 1, "high": 1})
        self.assertAlmostEqual(sum(summary["percentages"].values()), 100.0, places=6)
        self.assertEqual(summary["labels"]["high"], "1\n25.0%")

    def test_build_suspicion_explanation_table_prioritizes_top_scores(self):
        df = pd.DataFrame(
            {
                "reviewText": [
                    "A detailed review with model numbers 123 and shelf fit.",
                    "Great great great product!!! Best ever!!!",
                    "Love it love it love it!",
                ],
                "overall": [4, 5, 5],
                "suspicion_score": [0.2, 0.9, 0.7],
                "suspicion_level": ["low", "high", "medium"],
                "word_count": [10, 6, 5],
                "rating_mismatch_score": [0.1, 0.6, 0.2],
                "verifiability_score": [0.8, 0.2, 0.3],
                "consecutive_repeat_ratio": [0.0, 0.5, 0.2],
                "emotion_intensity": [0.1, 0.8, 0.4],
                "reviewer_name_suspicion": [0.0, 0.1, 0.0],
                "hype_density": [0.0, 0.4, 0.3],
            }
        )

        table = build_suspicion_explanation_table(df, top_n=2)

        self.assertEqual(len(table), 2)
        self.assertEqual(table.iloc[0]["rank"], 1)
        self.assertGreater(table.iloc[0]["suspicion_score"], table.iloc[1]["suspicion_score"])
        self.assertIn("why_flagged", table.columns)
        self.assertIn("review_excerpt", table.columns)
        self.assertTrue(table.iloc[0]["why_flagged"])


if __name__ == "__main__":
    unittest.main()

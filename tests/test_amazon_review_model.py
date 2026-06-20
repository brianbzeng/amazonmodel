import unittest

import pandas as pd

from amazon_review_model import prepare_binary_review_frame, train_tfidf_baseline


class TestAmazonReviewModel(unittest.TestCase):
    def test_prepare_binary_review_frame_drops_neutral_and_maps_labels(self):
        df = pd.DataFrame(
            {
                "reviewText": [
                    "This is excellent",
                    "Pretty good overall",
                    "It was fine",
                    "Not good",
                    "Terrible experience",
                ],
                "overall": [5, 4, 3, 2, 1],
            }
        )

        prepared = prepare_binary_review_frame(df)

        self.assertListEqual(prepared["label"].tolist(), [1, 1, 0, 0])
        self.assertNotIn(3, prepared["overall"].tolist())
        self.assertEqual(len(prepared), 4)

    def test_train_tfidf_baseline_returns_metrics(self):
        df = pd.DataFrame(
            {
                "reviewText": [
                    "absolutely loved this product",
                    "this was amazing and very useful",
                    "terrible quality and very bad",
                    "i hated it and it broke quickly",
                    "excellent value and great quality",
                    "worst purchase i ever made",
                    "very happy with this item",
                    "it was a complete waste",
                ],
                "label": [1, 1, 0, 0, 1, 0, 1, 0],
            }
        )

        result = train_tfidf_baseline(df, text_column="reviewText", label_column="label", test_size=0.25, random_state=100)

        self.assertIn("accuracy", result["metrics"])
        self.assertIn("f1_weighted", result["metrics"])
        self.assertGreaterEqual(result["metrics"]["accuracy"], 0.5)
        self.assertEqual(len(result["y_test"]), len(result["y_pred"]))


if __name__ == "__main__":
    unittest.main()

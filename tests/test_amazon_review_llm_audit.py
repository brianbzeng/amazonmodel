import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd
import requests

from amazon_review_llm_audit import (
    BLINDED_PROMPT_EXCLUDED_COLUMNS,
    build_blinded_batch_prompt,
    build_blinded_prompt,
    build_llm_agreement_summary,
    call_openrouter,
    create_balanced_audit_sample,
    load_scored_reviews,
    parse_llm_json_array_response,
    parse_llm_json_response,
    prompt_instructions,
    run_llm_audit,
)


class TestAmazonReviewLlmAudit(unittest.TestCase):
    def test_create_balanced_audit_sample_draws_from_each_level_deterministically(self):
        rows = []
        for level in ["low", "medium", "high"]:
            for idx in range(5):
                rows.append(
                    {
                        "reviewText": f"{level} review {idx}",
                        "summary": f"{level} summary",
                        "overall": 5,
                        "suspicion_level": level,
                        "suspicion_score": idx / 10,
                    }
                )
        df = pd.DataFrame(rows)

        first = create_balanced_audit_sample(df, per_level=2, random_state=7)
        second = create_balanced_audit_sample(df, per_level=2, random_state=7)

        self.assertEqual(first["suspicion_level"].value_counts().to_dict(), {"low": 2, "medium": 2, "high": 2})
        self.assertEqual(first["audit_id"].tolist(), second["audit_id"].tolist())
        self.assertTrue(first["audit_id"].is_unique)

    def test_create_balanced_audit_sample_requires_each_level(self):
        df = pd.DataFrame(
            {
                "reviewText": ["only medium"],
                "summary": ["medium"],
                "overall": [5],
                "suspicion_level": ["medium"],
                "suspicion_score": [0.5],
            }
        )

        with self.assertRaises(ValueError) as exc:
            create_balanced_audit_sample(df, per_level=2)

        self.assertIn("Cannot create balanced audit sample", str(exc.exception))

    def test_build_blinded_prompt_excludes_heuristic_outputs(self):
        row = pd.Series(
            {
                "audit_id": "audit-001",
                "reviewText": "Great great great product!!!",
                "summary": "Great",
                "overall": 5,
                "source_category": "Books",
                "suspicion_level": "high",
                "suspicion_score": 0.91,
                "why_flagged": "repeated phrasing",
            }
        )

        prompt = build_blinded_prompt(row)

        self.assertIn("audit-001", prompt)
        self.assertIn("Great great great product", prompt)
        for column in BLINDED_PROMPT_EXCLUDED_COLUMNS - {"suspicion_level", "suspicion_score"}:
            self.assertNotIn(column, prompt)
        self.assertNotIn("0.91", prompt)
        self.assertNotIn("repeated phrasing", prompt)

    def test_prompt_instructions_change_with_prompt_style(self):
        neutral = prompt_instructions("neutral")
        aligned = prompt_instructions("heuristic_aligned")
        binary_conservative = prompt_instructions("binary_conservative")
        binary_checklist = prompt_instructions("binary_checklist")
        high_recall = prompt_instructions("high_recall")
        binary_conservative_lower = binary_conservative.lower()
        binary_checklist_lower = binary_checklist.lower()
        high_recall_lower = high_recall.lower()

        self.assertIn("estimate suspicion", neutral)
        self.assertIn("specific details", aligned)
        self.assertIn("rating and review text conflict", aligned)
        self.assertIn("only use 'low'", binary_conservative_lower)
        self.assertIn("ambiguous cases should not be labeled 'low'", binary_conservative_lower)
        self.assertIn("specific product or usage details", binary_checklist_lower)
        self.assertIn("treat the review as needing human review", binary_checklist_lower)
        self.assertIn("highest priority for manual review", high_recall_lower)
        self.assertIn("do not reserve 'high' for proven fake reviews", high_recall_lower)
        self.assertNotEqual(neutral, aligned)
        self.assertNotEqual(binary_conservative, binary_checklist)
        self.assertNotEqual(high_recall, binary_conservative)

    def test_parse_llm_json_response_accepts_code_fenced_json(self):
        response_text = """```json
        {
          "llm_suspicion_level": "medium",
          "llm_suspicion_score": 0.62,
          "main_reasons": ["generic praise", "low detail"],
          "evidence_quote": "Great product",
          "needs_human_review": true
        }
        ```"""

        parsed = parse_llm_json_response(response_text)

        self.assertEqual(parsed["llm_suspicion_level"], "medium")
        self.assertAlmostEqual(parsed["llm_suspicion_score"], 0.62)
        self.assertTrue(parsed["needs_human_review"])

    def test_parse_llm_json_array_response_accepts_multiple_items(self):
        response_text = """```json
        [
          {
            "audit_id": "audit-0001",
            "llm_suspicion_level": "low",
            "llm_suspicion_score": 0.2,
            "main_reasons": ["specific detail"],
            "evidence_quote": "fits the shelf",
            "needs_human_review": false
          },
          {
            "audit_id": "audit-0002",
            "llm_suspicion_level": "high",
            "llm_suspicion_score": 0.81,
            "main_reasons": ["repetition"],
            "evidence_quote": "buy buy buy",
            "needs_human_review": true
          }
        ]
        ```"""

        parsed = parse_llm_json_array_response(response_text)

        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["audit_id"], "audit-0001")
        self.assertEqual(parsed[1]["llm_suspicion_level"], "high")

    def test_build_llm_agreement_summary_counts_level_matches(self):
        df = pd.DataFrame(
            {
                "suspicion_level": ["low", "medium", "high", "high"],
                "llm_suspicion_level": ["low", "high", "high", "medium"],
                "suspicion_score": [0.10, 0.52, 0.91, 0.87],
                "llm_suspicion_score": [0.12, 0.88, 0.93, 0.61],
            }
        )

        summary = build_llm_agreement_summary(df, top_k=2)

        self.assertEqual(summary["total_reviews"], 4)
        self.assertEqual(summary["exact_matches"], 2)
        self.assertAlmostEqual(summary["exact_match_rate"], 0.5)
        self.assertEqual(summary["adjacent_matches"], 4)
        self.assertAlmostEqual(summary["adjacent_match_rate"], 1.0)
        self.assertEqual(summary["binary_review_matches"], 4)
        self.assertAlmostEqual(summary["binary_review_match_rate"], 1.0)
        self.assertEqual(summary["top_risk_overlap_at_2"], 1)
        self.assertAlmostEqual(summary["top_risk_overlap_rate_at_2"], 0.5)
        self.assertEqual(summary["confusion_matrix"]["high"]["medium"], 1)

    def test_load_scored_reviews_combines_level_csvs_from_directory(self):
        with TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            for level in ["low", "medium", "high"]:
                pd.DataFrame(
                    {
                        "reviewText": [f"{level} review"],
                        "summary": [level],
                        "overall": [5],
                        "suspicion_level": [level],
                        "suspicion_score": [0.1],
                    }
                ).to_csv(output_dir / f"{level}_suspicion_reviews.csv", index=False)

            loaded = load_scored_reviews(input_dir=output_dir)

            self.assertEqual(len(loaded), 3)
            self.assertEqual(set(loaded["suspicion_level"]), {"low", "medium", "high"})

    def test_build_blinded_batch_prompt_contains_multiple_audit_ids(self):
        rows = [
            pd.Series({"audit_id": "audit-0001", "reviewText": "first review", "summary": "one", "overall": 4}),
            pd.Series({"audit_id": "audit-0002", "reviewText": "second review", "summary": "two", "overall": 5}),
        ]

        prompt = build_blinded_batch_prompt(rows)

        self.assertIn("audit-0001", prompt)
        self.assertIn("audit-0002", prompt)
        self.assertIn("[", prompt)
        self.assertIn("Return only valid JSON as an array", prompt)

    @patch("amazon_review_llm_audit.time.sleep")
    @patch("amazon_review_llm_audit.requests.post")
    def test_call_openrouter_retries_after_429_then_succeeds(self, mock_post: Mock, mock_sleep: Mock):
        rate_limited = Mock()
        rate_limited.status_code = 429
        rate_limited.headers = {"Retry-After": "3"}
        rate_limited.raise_for_status.side_effect = requests.HTTPError(response=rate_limited)

        successful = Mock()
        successful.raise_for_status.return_value = None
        successful.json.return_value = {
            "choices": [{"message": {"content": '{"llm_suspicion_level":"low","llm_suspicion_score":0.2,"main_reasons":["detail"],"evidence_quote":"text","needs_human_review":false}'}}]
        }

        mock_post.side_effect = [rate_limited, successful]

        response_text = call_openrouter("prompt", api_key="test-key", max_retries=2, retry_base_seconds=1.0)

        self.assertIn('"llm_suspicion_level":"low"', response_text)
        mock_sleep.assert_called_once_with(3.0)

    @patch("amazon_review_llm_audit.requests.post")
    def test_call_openrouter_raises_informative_error_when_payload_has_no_choices(self, mock_post: Mock):
        successful = Mock()
        successful.raise_for_status.return_value = None
        successful.json.return_value = {
            "id": "gen-123",
            "provider": "openrouter",
            "error": {
                "message": "No provider available for this request.",
                "code": 502,
            },
        }
        mock_post.return_value = successful

        with self.assertRaises(RuntimeError) as exc:
            call_openrouter("prompt", api_key="test-key", max_retries=0)

        self.assertIn("no choices", str(exc.exception).lower())
        self.assertIn("No provider available for this request.", str(exc.exception))

    @patch("amazon_review_llm_audit.requests.post")
    def test_call_openrouter_accepts_text_content_parts(self, mock_post: Mock):
        successful = Mock()
        successful.raise_for_status.return_value = None
        successful.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": '{"llm_suspicion_level":"medium",'},
                            {"type": "text", "text": '"llm_suspicion_score":0.5,"main_reasons":["mixed"],'},
                            {"type": "text", "text": '"evidence_quote":"quote","needs_human_review":true}'},
                        ]
                    }
                }
            ]
        }
        mock_post.return_value = successful

        response_text = call_openrouter("prompt", api_key="test-key", max_retries=0)

        self.assertIn('"llm_suspicion_level":"medium"', response_text)

    @patch("amazon_review_llm_audit.time.sleep")
    @patch("amazon_review_llm_audit.requests.post")
    def test_call_openrouter_retries_after_retryable_payload_error_then_succeeds(self, mock_post: Mock, mock_sleep: Mock):
        exhausted = Mock()
        exhausted.raise_for_status.return_value = None
        exhausted.json.return_value = {
            "error": {
                "message": "Upstream error from Nvidia: ResourceExhausted: Worker local total request limit reached (90/32)",
                "code": 502,
            }
        }

        successful = Mock()
        successful.raise_for_status.return_value = None
        successful.json.return_value = {
            "choices": [{"message": {"content": '{"llm_suspicion_level":"high","llm_suspicion_score":0.8,"main_reasons":["generic"],"evidence_quote":"wow","needs_human_review":true}'}}]
        }

        mock_post.side_effect = [exhausted, successful]

        response_text = call_openrouter("prompt", api_key="test-key", max_retries=2, retry_base_seconds=1.5)

        self.assertIn('"llm_suspicion_level":"high"', response_text)
        mock_sleep.assert_called_once_with(1.5)

    @patch("amazon_review_llm_audit.requests.post")
    def test_call_openrouter_uses_custom_openai_compatible_base_url_and_generation_settings(self, mock_post: Mock):
        successful = Mock()
        successful.raise_for_status.return_value = None
        successful.json.return_value = {
            "choices": [{"message": {"content": '{"llm_suspicion_level":"low","llm_suspicion_score":0.1,"main_reasons":["specific"],"evidence_quote":"text","needs_human_review":false}'}}]
        }
        mock_post.return_value = successful

        call_openrouter(
            "prompt",
            api_key="test-key",
            model="openai/gpt-oss-120b",
            api_base_url="https://api.pioneer.example/v1",
            temperature=0.0,
            max_tokens=4096,
            max_retries=0,
        )

        _, kwargs = mock_post.call_args
        self.assertEqual(kwargs["json"]["model"], "openai/gpt-oss-120b")
        self.assertEqual(kwargs["json"]["temperature"], 0.0)
        self.assertEqual(kwargs["json"]["max_tokens"], 4096)
        self.assertEqual(mock_post.call_args.args[0], "https://api.pioneer.example/v1/chat/completions")

    @patch("amazon_review_llm_audit.requests.post")
    def test_call_openrouter_explains_length_truncated_empty_content(self, mock_post: Mock):
        truncated = Mock()
        truncated.raise_for_status.return_value = None
        truncated.json.return_value = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": ""},
                }
            ],
            "usage": {"completion_tokens": 512},
        }
        mock_post.return_value = truncated

        with self.assertRaises(RuntimeError) as exc:
            call_openrouter("prompt", api_key="test-key", max_retries=0)

        self.assertIn("max tokens", str(exc.exception).lower())

    @patch("amazon_review_llm_audit.call_openrouter")
    def test_run_llm_audit_can_process_batches_with_multiple_workers(self, mock_call_openrouter: Mock):
        sample = pd.DataFrame(
            {
                "audit_id": ["audit-0001", "audit-0002", "audit-0003", "audit-0004"],
                "reviewText": ["one", "two", "three", "four"],
                "summary": ["one", "two", "three", "four"],
                "overall": [5, 4, 3, 2],
            }
        )

        def response_for_prompt(prompt: str, **_: object) -> str:
            ids = re.findall(r'"audit_id": "(audit-\d+)"', prompt)
            return json.dumps(
                [
                    {
                        "audit_id": audit_id,
                        "llm_suspicion_level": "medium",
                        "llm_suspicion_score": 0.5,
                        "main_reasons": ["parallel test"],
                        "evidence_quote": "quote",
                        "needs_human_review": True,
                    }
                    for audit_id in ids
                ]
            )

        mock_call_openrouter.side_effect = response_for_prompt

        results = run_llm_audit(
            sample,
            api_key="test-key",
            model="openai/gpt-oss-120b",
            batch_size=1,
            request_delay_seconds=0,
            max_workers=2,
            max_tokens=2048,
        )

        self.assertEqual(set(results["audit_id"]), set(sample["audit_id"]))
        self.assertEqual(mock_call_openrouter.call_count, 4)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from amazon_review_suspicion import add_suspicion_scores, assign_relative_suspicion_levels, export_suspicion_artifacts


DEFAULT_INPUT_DIR = Path("suspicion_outputs_500k_paper")
DEFAULT_OUTPUT_DIR = Path("llm_outputs")
DEFAULT_API_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_API_KEY_ENV = "OPENROUTER_API_KEY"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_PER_LEVEL = 100
DEFAULT_RANDOM_STATE = 42
DEFAULT_REQUEST_DELAY_SECONDS = 2.0
DEFAULT_MAX_RETRIES = 5
DEFAULT_RETRY_BASE_SECONDS = 10.0
DEFAULT_BATCH_SIZE = 5
DEFAULT_MAX_WORKERS = 1
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 4096
DEFAULT_PROMPT_STYLE = "neutral"
DEFAULT_TOP_K = 25
LEVEL_ORDER = ("low", "medium", "high")
PROMPT_STYLES = ("neutral", "heuristic_aligned", "strict_calibrated", "binary_conservative", "binary_checklist", "high_recall")
BLINDED_PROMPT_EXCLUDED_COLUMNS = {
    "suspicion_score",
    "suspicion_level",
    "suspicion_percentile",
    "why_flagged",
    "genuine_score",
}


class OpenRouterResponseError(RuntimeError):
    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


def prompt_instructions(prompt_style: str = DEFAULT_PROMPT_STYLE) -> str:
    normalized = str(prompt_style).strip().lower()
    if normalized == "neutral":
        return (
            "You are auditing Amazon reviews for signs that they may need human review. "
            "Use only the review evidence below. Do not claim any review is fake; estimate suspicion."
        )
    if normalized == "heuristic_aligned":
        return (
            "You are auditing Amazon reviews for signs that they may need human review. "
            "Focus on cues such as lack of specific details, repeated phrasing, very short generic wording, "
            "excessive emotional language, and cases where the rating and review text conflict. "
            "Use only the review evidence below. Do not claim any review is fake; estimate suspicion."
        )
    if normalized == "strict_calibrated":
        return (
            "You are auditing Amazon reviews for signs that they may need human review. "
            "Be conservative with low and high labels. Use 'low' when the review is specific, internally consistent, and natural. "
            "Use 'medium' for mixed or ambiguous signals. Use 'high' only when the review shows multiple strong warning signs such as "
            "generic wording, repeated phrasing, weak detail, exaggerated tone, or rating-text conflict. "
            "Use only the review evidence below. Do not claim any review is fake; estimate suspicion."
        )
    if normalized == "binary_conservative":
        return (
            "You are auditing Amazon reviews for signs that they may need human review. "
            "Your main goal is to separate clearly low-risk reviews from reviews that deserve further review. "
            "Only use 'low' when the review is clearly specific, internally consistent, natural sounding, and grounded in concrete experience. "
            "If a review is generic, lacks detail, feels repetitive, uses exaggerated praise, conflicts with its rating, or is simply ambiguous, "
            "do not default to 'low'. Ambiguous cases should not be labeled 'low'; use 'medium' instead. "
            "Reserve 'high' for reviews with multiple strong warning signs. "
            "Use only the review evidence below. Do not claim any review is fake; estimate suspicion."
        )
    if normalized == "binary_checklist":
        return (
            "You are auditing Amazon reviews for signs that they may need human review. "
            "Before choosing a label, mentally check for: specific product or usage details, natural wording, internal consistency, "
            "repetition, generic praise, exaggerated emotional tone, and rating-text conflict. "
            "Only use 'low' if the review passes that check cleanly and reads like a specific, natural customer experience. "
            "If one or more warning signs appear, or if the evidence is mixed, treat the review as needing human review and label it 'medium' or 'high'. "
            "Use 'high' only when several warning signs appear together. "
            "Use only the review evidence below. Do not claim any review is fake; estimate suspicion."
        )
    if normalized == "high_recall":
        return (
            "You are auditing Amazon reviews for signs that they may need human review. "
            "Keep the first decision binary: use 'low' only for clearly natural, specific, internally consistent reviews; otherwise the review needs review. "
            "Then calibrate severity. Use 'medium' when the review has one or two warning signs but still contains some plausible customer detail. "
            "Use 'high' for the highest priority for manual review: multiple warning signs together, severe generic wording, repeated phrasing, "
            "rating-text contradiction, very low-evidence promotional language, or a review that sounds templated rather than experiential. "
            "Do not reserve 'high' for proven fake reviews; high means strongest suspicion from the available text evidence. "
            "Use only the review evidence below. Do not claim any review is fake; estimate suspicion."
        )
    raise ValueError(f"Unsupported prompt style: {prompt_style}")


def create_balanced_audit_sample(
    df: pd.DataFrame,
    per_level: int = DEFAULT_PER_LEVEL,
    random_state: int = DEFAULT_RANDOM_STATE,
    level_column: str = "suspicion_level",
    require_all_levels: bool = True,
) -> pd.DataFrame:
    if level_column not in df.columns:
        raise KeyError(f"Missing required suspicion level column: {level_column}")
    if per_level <= 0:
        raise ValueError("per_level must be positive")

    sampled_frames: list[pd.DataFrame] = []
    counts = df[level_column].value_counts().to_dict()
    missing_levels: list[str] = []
    for level in LEVEL_ORDER:
        level_df = df[df[level_column] == level].copy()
        sample_size = min(per_level, len(level_df))
        if sample_size == 0:
            missing_levels.append(level)
            continue
        sampled_frames.append(level_df.sample(n=sample_size, random_state=random_state))

    if require_all_levels and missing_levels:
        raise ValueError(
            "Cannot create balanced audit sample because one or more suspicion levels are missing. "
            f"Missing levels: {missing_levels}. Available counts: {counts}."
        )

    if not sampled_frames:
        return pd.DataFrame()

    sampled = pd.concat(sampled_frames, ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    sampled.insert(0, "audit_id", [f"audit-{idx:04d}" for idx in range(1, len(sampled) + 1)])
    return sampled


def load_scored_reviews(input_dir: Path | None = DEFAULT_INPUT_DIR, input_csv: Path | None = None) -> pd.DataFrame:
    if input_csv is not None:
        return pd.read_csv(input_csv)

    if input_dir is None:
        raise ValueError("input_dir or input_csv must be provided.")

    frames: list[pd.DataFrame] = []
    for level in LEVEL_ORDER:
        csv_path = input_dir / f"{level}_suspicion_reviews.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing expected suspicion CSV: {csv_path}")
        frame = pd.read_csv(csv_path)
        if "suspicion_level" not in frame.columns:
            frame["suspicion_level"] = level
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def _clean_text(value: Any, max_chars: int = 1200) -> str:
    text = "" if pd.isna(value) else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def _row_to_blinded_payload(row: pd.Series) -> dict[str, Any]:
    return {
        "audit_id": row.get("audit_id", ""),
        "review_text": _clean_text(row.get("reviewText", "")),
        "summary": _clean_text(row.get("summary", ""), max_chars=300),
        "star_rating": row.get("overall", ""),
        "source_category": row.get("source_category", ""),
        "helpful_votes": row.get("helpful", ""),
    }


def build_blinded_prompt(row: pd.Series, prompt_style: str = DEFAULT_PROMPT_STYLE) -> str:
    review_payload = _row_to_blinded_payload(row)

    return (
        f"{prompt_instructions(prompt_style)}\n\n"
        f"Review evidence:\n{json.dumps(review_payload, ensure_ascii=False, indent=2)}\n\n"
        "Return only valid JSON with this schema:\n"
        "{\n"
        '  "llm_suspicion_level": "low | medium | high",\n'
        '  "llm_suspicion_score": 0.0,\n'
        '  "main_reasons": ["short reason"],\n'
        '  "evidence_quote": "short quote from the review",\n'
        '  "needs_human_review": true\n'
        "}"
    )


def build_blinded_batch_prompt(rows: list[pd.Series], prompt_style: str = DEFAULT_PROMPT_STYLE) -> str:
    review_payload = [_row_to_blinded_payload(row) for row in rows]

    return (
        f"{prompt_instructions(prompt_style)}\n\n"
        f"Review evidence:\n{json.dumps(review_payload, ensure_ascii=False, indent=2)}\n\n"
        "Return only valid JSON as an array. Include one object for each audit_id using this schema:\n"
        "[\n"
        "  {\n"
        '    "audit_id": "audit-0001",\n'
        '    "llm_suspicion_level": "low | medium | high",\n'
        '    "llm_suspicion_score": 0.0,\n'
        '    "main_reasons": ["short reason"],\n'
        '    "evidence_quote": "short quote from the review",\n'
        '    "needs_human_review": true\n'
        "  }\n"
        "]"
    )


def parse_llm_json_response(response_text: str) -> dict[str, Any]:
    cleaned = response_text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()

    parsed = json.loads(cleaned)
    level = str(parsed.get("llm_suspicion_level", "")).lower().strip()
    if level not in LEVEL_ORDER:
        raise ValueError(f"Invalid LLM suspicion level: {level}")

    score = float(parsed.get("llm_suspicion_score", 0.0))
    parsed["llm_suspicion_level"] = level
    parsed["llm_suspicion_score"] = max(0.0, min(1.0, score))
    parsed["main_reasons"] = parsed.get("main_reasons", [])
    parsed["needs_human_review"] = bool(parsed.get("needs_human_review", level == "high"))
    return parsed


def parse_llm_json_array_response(response_text: str) -> list[dict[str, Any]]:
    cleaned = response_text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise ValueError("LLM batch response must be a JSON array.")

    normalized: list[dict[str, Any]] = []
    for item in parsed:
        normalized_item = parse_llm_json_response(json.dumps(item))
        normalized_item["audit_id"] = str(item.get("audit_id", "")).strip()
        if not normalized_item["audit_id"]:
            raise ValueError("LLM batch response item is missing audit_id.")
        normalized.append(normalized_item)
    return normalized


def _chunk_rows(rows: list[pd.Series], batch_size: int) -> list[list[pd.Series]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [rows[idx : idx + batch_size] for idx in range(0, len(rows), batch_size)]


def _retry_delay_seconds(response: requests.Response | None, attempt: int, retry_base_seconds: float) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return float(retry_after)
            except ValueError:
                pass
    return retry_base_seconds * (2 ** max(0, attempt - 1))


def _chat_completions_url(api_base_url: str) -> str:
    normalized = api_base_url.rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized
    return f"{normalized}/chat/completions"


def _compact_json(value: Any, max_chars: int = 400) -> str:
    try:
        serialized = json.dumps(value, ensure_ascii=False)
    except TypeError:
        serialized = str(value)
    serialized = re.sub(r"\s+", " ", serialized).strip()
    if len(serialized) <= max_chars:
        return serialized
    return f"{serialized[:max_chars]}..."


def _extract_openrouter_message(payload: dict[str, Any]) -> str:
    error = payload.get("error")
    if isinstance(error, dict):
        message = error.get("message")
        if message:
            return str(message)
    if isinstance(error, str) and error.strip():
        return error.strip()
    message = payload.get("message")
    if isinstance(message, str) and message.strip():
        return message.strip()
    return ""


def _is_retryable_openrouter_payload(payload: dict[str, Any]) -> bool:
    error = payload.get("error")
    error_code = None
    error_message = _extract_openrouter_message(payload).lower()
    if isinstance(error, dict):
        error_code = error.get("code")
    return (
        (isinstance(error_code, int) and error_code >= 500)
        or "resourceexhausted" in error_message
        or "rate limit" in error_message
        or "too many requests" in error_message
        or "upstream error" in error_message
        or "provider unavailable" in error_message
    )


def _extract_openrouter_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices", [])
    if not choices:
        payload_message = _extract_openrouter_message(payload)
        detail = f" Details: {payload_message}" if payload_message else ""
        raise OpenRouterResponseError(
            f"OpenRouter returned no choices.{detail} Payload: {_compact_json(payload)}",
            retryable=_is_retryable_openrouter_payload(payload),
        )

    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, list):
        text_parts = [part.get("text", "") for part in content if isinstance(part, dict) and part.get("text")]
        content = "\n".join(text_parts)
    if not content:
        finish_reason = choices[0].get("finish_reason")
        hint = ""
        if finish_reason == "length":
            hint = " The provider stopped because it reached the max tokens output limit; rerun with a larger --max-tokens value."
        raise OpenRouterResponseError(
            f"OpenRouter response did not include text.{hint} Payload: {_compact_json(payload)}",
            retryable=_is_retryable_openrouter_payload(payload),
        )
    return str(content)


def call_openrouter(
    prompt: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    api_base_url: str = DEFAULT_API_BASE_URL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
) -> str:
    url = _chat_completions_url(api_base_url)
    for attempt in range(1, max_retries + 2):
        response: requests.Response | None = None
        try:
            response = requests.post(
                url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                },
                timeout=120,
            )
            response.raise_for_status()
            payload = response.json()
            return _extract_openrouter_content(payload)
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            is_retryable = status_code == 429 or (status_code is not None and status_code >= 500)
            if not is_retryable or attempt > max_retries:
                raise
            time.sleep(_retry_delay_seconds(exc.response, attempt, retry_base_seconds))
        except OpenRouterResponseError as exc:
            if not exc.retryable or attempt > max_retries:
                raise
            time.sleep(retry_base_seconds * (2 ** max(0, attempt - 1)))

    raise RuntimeError("OpenRouter request exhausted retries without returning a response.")


def _result_rows_from_parsed_items(batch_rows: list[pd.Series], parsed_items: list[dict[str, Any]], raw_response: str) -> list[dict[str, Any]]:
    parsed_by_id = {item["audit_id"]: item for item in parsed_items}
    expected_ids = {str(row["audit_id"]) for row in batch_rows}
    missing_ids = expected_ids.difference(parsed_by_id)
    if missing_ids:
        raise RuntimeError(f"LLM batch response is missing audit IDs: {sorted(missing_ids)}")

    result_rows: list[dict[str, Any]] = []
    for row in batch_rows:
        parsed = parsed_by_id[str(row["audit_id"])]
        result_rows.append(
            {
                "audit_id": row["audit_id"],
                "llm_suspicion_level": parsed["llm_suspicion_level"],
                "llm_suspicion_score": parsed["llm_suspicion_score"],
                "llm_main_reasons": "; ".join(map(str, parsed.get("main_reasons", []))),
                "llm_evidence_quote": parsed.get("evidence_quote", ""),
                "llm_needs_human_review": parsed.get("needs_human_review", False),
                "llm_raw_response": raw_response,
            }
        )
    return result_rows


def _sort_result_rows(rows: list[dict[str, Any]], sample_df: pd.DataFrame) -> list[dict[str, Any]]:
    order = {str(audit_id): idx for idx, audit_id in enumerate(sample_df["audit_id"].astype(str))}
    return sorted(rows, key=lambda row: order.get(str(row.get("audit_id", "")), len(order)))


def _audit_batch(
    batch_rows: list[pd.Series],
    api_key: str,
    model: str,
    dry_run: bool,
    prompt_style: str,
    api_base_url: str,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    retry_base_seconds: float,
) -> list[dict[str, Any]]:
    prompt = build_blinded_batch_prompt(batch_rows, prompt_style=prompt_style)
    if dry_run:
        parsed_items = []
        for row in batch_rows:
            parsed_items.append(
                {
                    "audit_id": row["audit_id"],
                    "llm_suspicion_level": "medium",
                    "llm_suspicion_score": 0.5,
                    "main_reasons": ["dry run placeholder"],
                    "evidence_quote": _clean_text(row.get("reviewText", ""), max_chars=80),
                    "needs_human_review": False,
                }
            )
        raw_response = json.dumps(parsed_items)
    else:
        raw_response = call_openrouter(
            prompt,
            api_key=api_key,
            model=model,
            api_base_url=api_base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=max_retries,
            retry_base_seconds=retry_base_seconds,
        )
        parsed_items = parse_llm_json_array_response(raw_response)

    return _result_rows_from_parsed_items(batch_rows, parsed_items, raw_response)


def run_llm_audit(
    sample_df: pd.DataFrame,
    api_key: str,
    model: str = DEFAULT_MODEL,
    api_base_url: str = DEFAULT_API_BASE_URL,
    dry_run: bool = False,
    prompt_style: str = DEFAULT_PROMPT_STYLE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_workers: int = DEFAULT_MAX_WORKERS,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    request_delay_seconds: float = DEFAULT_REQUEST_DELAY_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_seconds: float = DEFAULT_RETRY_BASE_SECONDS,
    existing_results: pd.DataFrame | None = None,
    checkpoint_path: Path | None = None,
) -> pd.DataFrame:
    completed_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    if existing_results is not None and not existing_results.empty:
        rows.extend(existing_results.to_dict(orient="records"))
        completed_ids = set(existing_results["audit_id"].astype(str))

    pending_rows = [row for _, row in sample_df.iterrows() if str(row["audit_id"]) not in completed_ids]
    batches = _chunk_rows(pending_rows, batch_size=batch_size)
    max_workers = max(1, int(max_workers))

    if max_workers == 1 or len(batches) <= 1:
        for batch_rows in batches:
            rows.extend(
                _audit_batch(
                    batch_rows,
                    api_key=api_key,
                    model=model,
                    dry_run=dry_run,
                    prompt_style=prompt_style,
                    api_base_url=api_base_url,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_retries=max_retries,
                    retry_base_seconds=retry_base_seconds,
                )
            )
            rows = _sort_result_rows(rows, sample_df)
            if checkpoint_path is not None:
                pd.DataFrame(rows).to_csv(checkpoint_path, index=False)
            if not dry_run and request_delay_seconds > 0:
                time.sleep(request_delay_seconds)
        return pd.DataFrame(_sort_result_rows(rows, sample_df))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for batch_rows in batches:
            futures.append(
                executor.submit(
                    _audit_batch,
                    batch_rows,
                    api_key,
                    model,
                    dry_run,
                    prompt_style,
                    api_base_url,
                    temperature,
                    max_tokens,
                    max_retries,
                    retry_base_seconds,
                )
            )
            if not dry_run and request_delay_seconds > 0:
                time.sleep(request_delay_seconds)

        for future in as_completed(futures):
            rows.extend(future.result())
            rows = _sort_result_rows(rows, sample_df)
            if checkpoint_path is not None:
                pd.DataFrame(rows).to_csv(checkpoint_path, index=False)

    return pd.DataFrame(_sort_result_rows(rows, sample_df))


def build_llm_agreement_summary(
    df: pd.DataFrame,
    heuristic_level_column: str = "suspicion_level",
    llm_level_column: str = "llm_suspicion_level",
    heuristic_score_column: str = "suspicion_score",
    llm_score_column: str = "llm_suspicion_score",
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    required = {heuristic_level_column, llm_level_column}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise KeyError(f"Missing required columns: {', '.join(missing)}")

    total = len(df)
    exact_matches = int((df[heuristic_level_column] == df[llm_level_column]).sum())
    level_rank = {level: idx for idx, level in enumerate(LEVEL_ORDER)}
    adjacent_matches = int(
        (
            df[[heuristic_level_column, llm_level_column]]
            .apply(lambda row: abs(level_rank[row[heuristic_level_column]] - level_rank[row[llm_level_column]]) <= 1, axis=1)
            .sum()
        )
    )
    heuristic_binary = df[heuristic_level_column].isin(["medium", "high"])
    llm_binary = df[llm_level_column].isin(["medium", "high"])
    binary_review_matches = int((heuristic_binary == llm_binary).sum())
    confusion = pd.crosstab(df[heuristic_level_column], df[llm_level_column])
    confusion = confusion.reindex(index=LEVEL_ORDER, columns=LEVEL_ORDER, fill_value=0)
    identity_series = df["audit_id"].astype(str) if "audit_id" in df.columns else df.index.to_series().astype(str)

    top_risk_overlap_at_k = None
    top_risk_overlap_rate_at_k = None
    if heuristic_score_column in df.columns and llm_score_column in df.columns and len(df) > 0:
        k = min(top_k, len(df))
        heuristic_top = set(identity_series.loc[df.nlargest(k, heuristic_score_column).index])
        llm_top = set(identity_series.loc[df.nlargest(k, llm_score_column).index])
        overlap = len(heuristic_top.intersection(llm_top))
        top_risk_overlap_at_k = overlap
        top_risk_overlap_rate_at_k = 0.0 if k == 0 else overlap / k

    return {
        "total_reviews": total,
        "exact_matches": exact_matches,
        "exact_match_rate": 0.0 if total == 0 else exact_matches / total,
        "adjacent_matches": adjacent_matches,
        "adjacent_match_rate": 0.0 if total == 0 else adjacent_matches / total,
        "binary_review_matches": binary_review_matches,
        "binary_review_match_rate": 0.0 if total == 0 else binary_review_matches / total,
        "top_risk_overlap_at_25": top_risk_overlap_at_k if top_k == 25 else None,
        "top_risk_overlap_rate_at_25": top_risk_overlap_rate_at_k if top_k == 25 else None,
        f"top_risk_overlap_at_{min(top_k, len(df)) if len(df) > 0 else top_k}": top_risk_overlap_at_k,
        f"top_risk_overlap_rate_at_{min(top_k, len(df)) if len(df) > 0 else top_k}": top_risk_overlap_rate_at_k,
        "confusion_matrix": confusion.to_dict(orient="index"),
    }


def build_disagreement_cases(
    df: pd.DataFrame,
    heuristic_level_column: str = "suspicion_level",
    llm_level_column: str = "llm_suspicion_level",
    heuristic_score_column: str = "suspicion_score",
    llm_score_column: str = "llm_suspicion_score",
    top_n: int = 25,
) -> pd.DataFrame:
    required = {heuristic_level_column, llm_level_column}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise KeyError(f"Missing required columns: {', '.join(missing)}")

    level_rank = {level: idx for idx, level in enumerate(LEVEL_ORDER)}
    disagreements = df[df[heuristic_level_column] != df[llm_level_column]].copy()
    if disagreements.empty:
        return disagreements

    disagreements["disagreement_distance"] = disagreements.apply(
        lambda row: abs(level_rank[row[heuristic_level_column]] - level_rank[row[llm_level_column]]),
        axis=1,
    )
    if heuristic_score_column in disagreements.columns and llm_score_column in disagreements.columns:
        disagreements["score_gap"] = (disagreements[heuristic_score_column] - disagreements[llm_score_column]).abs()
        disagreements = disagreements.sort_values(
            ["disagreement_distance", "score_gap"],
            ascending=[False, False],
        )
    else:
        disagreements = disagreements.sort_values("disagreement_distance", ascending=False)
    return disagreements.head(top_n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a blinded OpenAI-compatible LLM audit over balanced suspicion samples.")
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--sample-size", type=int, default=50_000)
    parser.add_argument("--per-level", type=int, default=DEFAULT_PER_LEVEL)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--api-base-url", type=str, default=os.environ.get("LLM_API_BASE_URL", DEFAULT_API_BASE_URL))
    parser.add_argument("--api-key-env", type=str, default=DEFAULT_API_KEY_ENV)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--prompt-style", choices=PROMPT_STYLES, default=DEFAULT_PROMPT_STYLE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--request-delay-seconds", type=float, default=DEFAULT_REQUEST_DELAY_SECONDS)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--retry-base-seconds", type=float, default=DEFAULT_RETRY_BASE_SECONDS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.input_csv is not None or args.input_dir.exists():
        scored = load_scored_reviews(input_dir=args.input_dir, input_csv=args.input_csv)
    else:
        from amazon_review_data import load_balanced_category_dataframe

        raw = load_balanced_category_dataframe("all", sample_size=args.sample_size)
        scored = assign_relative_suspicion_levels(add_suspicion_scores(raw))
        export_suspicion_artifacts(scored, output_dir=args.output_dir / "heuristic_outputs")

    sample = create_balanced_audit_sample(
        scored,
        per_level=args.per_level,
        random_state=args.random_state,
    )
    blinded_columns = [
        column
        for column in ["audit_id", "reviewText", "summary", "overall", "source_category", "helpful"]
        if column in sample.columns
    ]
    sample[blinded_columns].to_csv(args.output_dir / "blinded_llm_sample.csv", index=False)
    sample.to_csv(args.output_dir / "heuristic_sample_with_labels.csv", index=False)

    api_key = os.environ.get(args.api_key_env, "")
    if not args.dry_run and not api_key:
        raise RuntimeError(f"Set {args.api_key_env} or run with --dry-run.")

    checkpoint_path = args.output_dir / "llm_audit_results.csv"
    run_config_path = args.output_dir / "llm_run_config.json"
    current_config = {
        "api_base_url": args.api_base_url,
        "model": args.model,
        "prompt_style": args.prompt_style,
        "batch_size": args.batch_size,
        "max_workers": args.max_workers,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "per_level": args.per_level,
        "random_state": args.random_state,
    }
    existing_results = None
    if run_config_path.exists():
        with run_config_path.open("r", encoding="utf-8") as handle:
            prior_config = json.load(handle)
        if prior_config == current_config and checkpoint_path.exists():
            existing_results = pd.read_csv(checkpoint_path)
        elif checkpoint_path.exists():
            raise RuntimeError(
                f"Existing output config in {run_config_path} does not match the current run. "
                "Use a new --output-dir for each prompt/model experiment."
            )
    elif checkpoint_path.exists():
        existing_results = pd.read_csv(checkpoint_path)
    with run_config_path.open("w", encoding="utf-8") as handle:
        json.dump(current_config, handle, indent=2)

    llm_results = run_llm_audit(
        sample,
        api_key=api_key,
        model=args.model,
        api_base_url=args.api_base_url,
        dry_run=args.dry_run,
        prompt_style=args.prompt_style,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        request_delay_seconds=args.request_delay_seconds,
        max_retries=args.max_retries,
        retry_base_seconds=args.retry_base_seconds,
        existing_results=existing_results,
        checkpoint_path=checkpoint_path,
    )
    merged = sample.merge(llm_results, on="audit_id", how="left")
    summary = build_llm_agreement_summary(merged)
    disagreements = build_disagreement_cases(merged)

    llm_results.to_csv(checkpoint_path, index=False)
    merged.to_csv(args.output_dir / "llm_heuristic_comparison.csv", index=False)
    disagreements.to_csv(args.output_dir / "llm_disagreement_cases.csv", index=False)
    with (args.output_dir / "llm_agreement_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

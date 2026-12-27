"""Evaluation metrics, RAM monitoring, and failure analysis utilities."""

from __future__ import annotations

import re
import threading
import time
from typing import Any

import pandas as pd
import psutil

import config


def get_current_ram_mb() -> float:
    """Return current process RSS memory usage in megabytes."""
    return psutil.Process().memory_info().rss / (1024 * 1024)


def get_system_ram_snapshot() -> dict[str, float]:
    """Return system-wide RAM statistics in GB for dashboard display."""
    vm = psutil.virtual_memory()
    return {
        "total_gb": round(vm.total / (1024**3), 2),
        "available_gb": round(vm.available / (1024**3), 2),
        "used_gb": round(vm.used / (1024**3), 2),
        "percent": float(vm.percent),
        "process_mb": round(get_current_ram_mb(), 1),
    }


class PeakRAMTracker:
    """Background sampler that records peak process RSS RAM during an operation."""

    def __init__(self, interval_seconds: float = 0.25) -> None:
        self.interval = interval_seconds
        self.peak_mb: float = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_loop(self) -> None:
        while not self._stop_event.is_set():
            current = get_current_ram_mb()
            if current > self.peak_mb:
                self.peak_mb = current
            time.sleep(self.interval)

    def __enter__(self) -> "PeakRAMTracker":
        self.peak_mb = get_current_ram_mb()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        final_ram = get_current_ram_mb()
        if final_ram > self.peak_mb:
            self.peak_mb = final_ram


def _normalize_text(text: str) -> str:
    """Lowercase and remove punctuation for fair token-overlap scoring."""
    return re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower()).strip()


def _tokenize_content_words(text: str) -> set[str]:
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of",
        "in", "on", "at", "for", "with", "by", "and", "or", "as", "that", "this",
        "it", "from", "into", "their", "its", "can", "will", "not", "no", "yes",
        "page", "document", "according", "based",
    }
    return {t for t in _normalize_text(text).split() if len(t) > 1 and t not in stopwords}


def judge_answer(
    difficulty: str,
    expected_answer: str,
    actual_answer: str,
    retrieved_text: str,
    overlap_threshold: float = 0.45,
) -> tuple[str, str, str]:
    """Heuristically grade a single RAG answer without inventing scores.

    Returns:
        (correctness, hallucination_status, reason)
        - correctness: "Correct" or "Incorrect"
        - hallucination_status: "No" or "Yes"
        - reason: Short explanation for transparent human review
    """
    diff = str(difficulty).strip().lower()
    actual_norm = str(actual_answer or "").strip().lower()
    not_found_norm = config.NOT_FOUND_MESSAGE.lower()
    refused = not_found_norm in actual_norm or "could not find" in actual_norm or "not mentioned in the" in actual_norm

    if diff == "unanswerable":
        if refused:
            return "Correct", "No", "Properly refused unanswerable question."
        return (
            "Incorrect",
            "Yes",
            "Answered an unanswerable question instead of refusing (hallucination risk).",
        )

    # Answerable (easy or hard)
    if refused:
        return "Incorrect", "No", "Missed answer present in document (false refusal)."

    expected_tokens = _tokenize_content_words(expected_answer)
    actual_tokens = _tokenize_content_words(actual_answer)
    context_tokens = _tokenize_content_words(retrieved_text)

    if not expected_tokens:
        # Template/blank expected answer cannot be auto-graded as correct
        return "Incorrect", "Unknown", "Expected answer is empty; manual verification required."

    expected_recall = len(expected_tokens & actual_tokens) / len(expected_tokens)

    # Check if answer introduces many content terms not present in retrieved context or expected answer
    supported_tokens = context_tokens | expected_tokens
    unsupported_tokens = actual_tokens - supported_tokens
    unsupported_ratio = len(unsupported_tokens) / max(1, len(actual_tokens))
    is_hallucination = unsupported_ratio > 0.55 and len(unsupported_tokens) >= 4

    hallucination_status = "Yes" if is_hallucination else "No"

    if expected_recall >= overlap_threshold and not is_hallucination:
        return "Correct", hallucination_status, f"Token recall {expected_recall:.0%} (>= {overlap_threshold:.0%})."

    if is_hallucination:
        return (
            "Incorrect",
            "Yes",
            f"Unsupported claims detected ({unsupported_ratio:.0%} tokens absent from retrieved context).",
        )

    return (
        "Incorrect",
        "No",
        f"Low expected-answer overlap ({expected_recall:.0%}, needed >= {overlap_threshold:.0%}).",
    )


def compute_evaluation_summary(df: pd.DataFrame, peak_ram_mb: float | None = None) -> dict[str, Any]:
    """Calculate all Part B evaluation metrics from an evaluation results DataFrame."""
    required_cols = {"Difficulty", "Correctness", "Hallucination status", "Response time"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Evaluation DataFrame is missing required columns: {sorted(missing)}")

    total = len(df)
    if total == 0:
        return {
            "total_questions": 0,
            "correct_answers": 0,
            "incorrect_answers": 0,
            "hallucinations": 0,
            "answer_accuracy": 0.0,
            "easy_accuracy": 0.0,
            "hard_accuracy": 0.0,
            "unanswerable_rejection_accuracy": 0.0,
            "hallucination_rate": 0.0,
            "avg_response_time": 0.0,
            "peak_ram_mb": float(peak_ram_mb or 0.0),
        }

    norm_diff = df["Difficulty"].astype(str).str.strip().str.lower()
    norm_corr = df["Correctness"].astype(str).str.strip().str.lower()
    norm_hall = df["Hallucination status"].astype(str).str.strip().str.lower()

    correct_mask = norm_corr.isin(["correct", "yes", "true", "1"])
    hall_mask = norm_hall.isin(["yes", "hallucinated", "true", "1"])

    def _subset_accuracy(label: str) -> float:
        subset = df[norm_diff == label]
        if len(subset) == 0:
            return 0.0
        sub_corr = subset["Correctness"].astype(str).str.strip().str.lower()
        return round(float(sub_corr.isin(["correct", "yes", "true", "1"]).mean() * 100), 2)

    correct_count = int(correct_mask.sum())
    incorrect_count = int(total - correct_count)
    hallucination_count = int(hall_mask.sum())

    response_times = pd.to_numeric(df["Response time"], errors="coerce").dropna()
    avg_time = round(float(response_times.mean()), 3) if not response_times.empty else 0.0

    return {
        "total_questions": int(total),
        "correct_answers": correct_count,
        "incorrect_answers": incorrect_count,
        "hallucinations": hallucination_count,
        "answer_accuracy": round(correct_count / total * 100, 2),
        "easy_accuracy": _subset_accuracy("easy"),
        "hard_accuracy": _subset_accuracy("hard"),
        "unanswerable_rejection_accuracy": _subset_accuracy("unanswerable"),
        "hallucination_rate": round(hallucination_count / total * 100, 2),
        "avg_response_time": avg_time,
        "peak_ram_mb": round(float(peak_ram_mb or 0.0), 1),
    }


def identify_worst_failures(df: pd.DataFrame, top_n: int = 3) -> list[dict[str, str]]:
    """Identify the top_n worst failures and suggest concrete improvements."""
    if df.empty:
        return []

    norm_corr = df["Correctness"].astype(str).str.strip().str.lower()
    failures = df[~norm_corr.isin(["correct", "yes", "true", "1"])].copy()
    if failures.empty:
        return []

    # Prioritize hallucinations on unanswerable/hard questions, then slower failures
    def _severity(row: pd.Series) -> tuple[int, int, float]:
        hall = 1 if str(row.get("Hallucination status", "")).strip().lower() == "yes" else 0
        unans = 1 if str(row.get("Difficulty", "")).strip().lower() == "unanswerable" else 0
        hard = 1 if str(row.get("Difficulty", "")).strip().lower() == "hard" else 0
        rt = float(pd.to_numeric(row.get("Response time", 0.0), errors="coerce") or 0.0)
        return (hall, unans * 2 + hard, rt)

    failures["_sev"] = failures.apply(_severity, axis=1)
    failures = failures.sort_values("_sev", ascending=False).head(top_n)

    recommendations: list[dict[str, str]] = []
    for _, row in failures.iterrows():
        diff = str(row.get("Difficulty", ""))
        hall = str(row.get("Hallucination status", "")).lower() == "yes"
        actual = str(row.get("Actual answer", ""))
        refused = config.NOT_FOUND_MESSAGE.lower() in actual.lower()

        if hall and diff.lower() == "unanswerable":
            rec = (
                "Increase MIN_RELEVANCE_SCORE (e.g., from 0.25 to 0.35) and tighten "
                "the refusal instruction in SYSTEM_PROMPT so off-topic queries are rejected before generation."
            )
        elif hall:
            rec = (
                "Reduce temperature to 0.0, tighten prompt grounding, and inspect whether "
                "chunks mix unrelated sections; consider adding a cross-encoder reranker."
            )
        elif refused:
            rec = (
                "False refusal — likely a retrieval miss. Try smaller/larger chunk size, "
                "higher chunk overlap, or increasing top_k from 4 to 6."
            )
        else:
            rec = (
                "Answer partially missed key facts. Verify exact phrasing in the PDF, "
                "adjust chunk size so tables/lists aren't split, or inspect retrieved pages."
            )

        recommendations.append(
            {
                "Question ID": str(row.get("Question ID", "")),
                "Difficulty": diff,
                "Question": str(row.get("Question", "")),
                "Expected answer": str(row.get("Expected answer", "")),
                "Actual answer": actual,
                "Source page": str(row.get("Source page", "")),
                "Hallucination status": str(row.get("Hallucination status", "")),
                "Recommendation": rec,
            }
        )

    return recommendations

"""Part B evaluation runner: Experiment A (baseline) vs Experiment B (chunk size only).

Runs genuine queries against the local RAG pipeline and local Qwen model,
measures response time and peak RAM, saves CSV/Excel reports, and generates
clean Matplotlib comparison charts. Never fabricates results.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Any

import matplotlib
matplotlib.use("Agg")  # Headless backend safe for servers and tests
import matplotlib.pyplot as plt
import pandas as pd

import config
from modules.pdf_processor import ProcessedDocument
from modules.rag_pipeline import RAGPipeline, build_or_load_index
from modules.local_llm import LocalLLM
from modules.metrics import (
    PeakRAMTracker,
    compute_evaluation_summary,
    identify_worst_failures,
    judge_answer,
)

EVAL_COLUMNS = [
    "Question ID",
    "Difficulty",
    "Question",
    "Expected answer",
    "Actual answer",
    "Retrieved passages",
    "Source page",
    "Correctness",
    "Hallucination status",
    "Response time",
    "Grading notes",
]


@dataclass
class ExperimentResult:
    """Complete output of one evaluation experiment run."""

    name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    results_df: pd.DataFrame
    summary: dict[str, Any]
    worst_failures: list[dict[str, str]]


def load_questions_csv(csv_path: Path | str = config.QUESTIONS_TEMPLATE_PATH) -> pd.DataFrame:
    """Load an evaluation questions CSV and validate required columns."""
    df = pd.read_csv(csv_path)
    required = {"Question ID", "Difficulty", "Question", "Expected answer"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Questions CSV missing columns: {sorted(missing)}")
    return df


def run_single_experiment(
    name: str,
    document: ProcessedDocument,
    questions_df: pd.DataFrame,
    chunk_size: int,
    chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
    top_k: int = config.DEFAULT_TOP_K,
    llm: LocalLLM | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    embed_fn=None,
    query_embed_fn=None,
) -> ExperimentResult:
    """Run all questions in questions_df against one retrieval configuration."""
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})."
        )

    rows: list[dict[str, Any]] = []
    total = len(questions_df)

    with PeakRAMTracker() as ram_tracker:
        store, _chunks, _from_cache = build_or_load_index(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force_reindex=False,
            embed_fn=embed_fn,
        )
        pipeline = RAGPipeline(vector_store=store, document=document, llm=llm)

        for i, (_, qrow) in enumerate(questions_df.iterrows(), start=1):
            qid = str(qrow["Question ID"])
            difficulty = str(qrow["Difficulty"]).strip()
            question = str(qrow["Question"]).strip()
            expected = "" if pd.isna(qrow["Expected answer"]) else str(qrow["Expected answer"]).strip()

            if progress_callback:
                progress_callback(i, total, f"[{name}] {qid}: {question[:60]}")

            rag_ans = pipeline.answer_question(
                question,
                top_k=top_k,
                query_embed_fn=query_embed_fn,
            )

            retrieved_text = "\n---\n".join(
                f"[Page {c.page_number} | {c.score:.2f}] {c.text[:280]}"
                for c in rag_ans.citations
            )
            pages = sorted({c.page_number for c in rag_ans.citations})
            source_page_str = ", ".join(str(p) for p in pages) if pages else "None"

            correctness, hall_status, notes = judge_answer(
                difficulty=difficulty,
                expected_answer=expected,
                actual_answer=rag_ans.answer,
                retrieved_text="\n".join(c.text for c in rag_ans.citations),
            )

            rows.append(
                {
                    "Question ID": qid,
                    "Difficulty": difficulty,
                    "Question": question,
                    "Expected answer": expected,
                    "Actual answer": rag_ans.answer,
                    "Retrieved passages": retrieved_text,
                    "Source page": source_page_str,
                    "Correctness": correctness,
                    "Hallucination status": hall_status,
                    "Response time": round(rag_ans.response_time_seconds, 3),
                    "Grading notes": notes,
                }
            )

    results_df = pd.DataFrame(rows, columns=EVAL_COLUMNS)
    summary = compute_evaluation_summary(results_df, peak_ram_mb=ram_tracker.peak_mb)
    worst = identify_worst_failures(results_df, top_n=3)

    return ExperimentResult(
        name=name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        results_df=results_df,
        summary=summary,
        worst_failures=worst,
    )


def build_comparison_table(exp_a: ExperimentResult, exp_b: ExperimentResult) -> pd.DataFrame:
    """Create a side-by-side comparison DataFrame for Experiment A vs B."""
    rows = [
        ("Chunk size (chars)", exp_a.chunk_size, exp_b.chunk_size, exp_b.chunk_size - exp_a.chunk_size),
        ("Chunk overlap (chars)", exp_a.chunk_overlap, exp_b.chunk_overlap, 0),
        ("Top-k passages", exp_a.top_k, exp_b.top_k, 0),
        ("Answer accuracy (%)", exp_a.summary["answer_accuracy"], exp_b.summary["answer_accuracy"],
         round(exp_b.summary["answer_accuracy"] - exp_a.summary["answer_accuracy"], 2)),
        ("Easy accuracy (%)", exp_a.summary["easy_accuracy"], exp_b.summary["easy_accuracy"],
         round(exp_b.summary["easy_accuracy"] - exp_a.summary["easy_accuracy"], 2)),
        ("Hard accuracy (%)", exp_a.summary["hard_accuracy"], exp_b.summary["hard_accuracy"],
         round(exp_b.summary["hard_accuracy"] - exp_a.summary["hard_accuracy"], 2)),
        ("Unanswerable rejection (%)", exp_a.summary["unanswerable_rejection_accuracy"],
         exp_b.summary["unanswerable_rejection_accuracy"],
         round(exp_b.summary["unanswerable_rejection_accuracy"] - exp_a.summary["unanswerable_rejection_accuracy"], 2)),
        ("Hallucination rate (%)", exp_a.summary["hallucination_rate"], exp_b.summary["hallucination_rate"],
         round(exp_b.summary["hallucination_rate"] - exp_a.summary["hallucination_rate"], 2)),
        ("Avg response time (s)", exp_a.summary["avg_response_time"], exp_b.summary["avg_response_time"],
         round(exp_b.summary["avg_response_time"] - exp_a.summary["avg_response_time"], 3)),
        ("Peak RAM (MB)", exp_a.summary["peak_ram_mb"], exp_b.summary["peak_ram_mb"],
         round(exp_b.summary["peak_ram_mb"] - exp_a.summary["peak_ram_mb"], 1)),
    ]
    return pd.DataFrame(rows, columns=["Metric", exp_a.name, exp_b.name, "Delta (B - A)"])


def generate_comparison_chart(
    exp_a: ExperimentResult,
    exp_b: ExperimentResult,
    output_path: Path | None = None,
) -> plt.Figure:
    """Create a Matplotlib figure comparing Experiment A and Experiment B."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor("#ffffff")

    labels = ["Overall", "Easy", "Hard", "Unans.\nReject", "Halluc.\nRate"]
    vals_a = [
        exp_a.summary["answer_accuracy"],
        exp_a.summary["easy_accuracy"],
        exp_a.summary["hard_accuracy"],
        exp_a.summary["unanswerable_rejection_accuracy"],
        exp_a.summary["hallucination_rate"],
    ]
    vals_b = [
        exp_b.summary["answer_accuracy"],
        exp_b.summary["easy_accuracy"],
        exp_b.summary["hard_accuracy"],
        exp_b.summary["unanswerable_rejection_accuracy"],
        exp_b.summary["hallucination_rate"],
    ]

    x = range(len(labels))
    width = 0.36
    axes[0].bar([i - width / 2 for i in x], vals_a, width, label=f"{exp_a.name} ({exp_a.chunk_size})", color="#4F46E5")
    axes[0].bar([i + width / 2 for i in x], vals_b, width, label=f"{exp_b.name} ({exp_b.chunk_size})", color="#7C3AED")
    axes[0].set_ylim(0, 110)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Accuracy & Hallucination Rate")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(labels)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Second chart: response time & peak RAM
    perf_labels = ["Avg Response\nTime (s)", "Peak RAM\n(GB)"]
    perf_a = [exp_a.summary["avg_response_time"], exp_a.summary["peak_ram_mb"] / 1024]
    perf_b = [exp_b.summary["avg_response_time"], exp_b.summary["peak_ram_mb"] / 1024]
    px = range(len(perf_labels))
    axes[1].bar([i - width / 2 for i in px], perf_a, width, label=exp_a.name, color="#2563EB")
    axes[1].bar([i + width / 2 for i in px], perf_b, width, label=exp_b.name, color="#9333EA")
    axes[1].set_title("Latency & Peak RAM")
    axes[1].set_xticks(list(px))
    axes[1].set_xticklabels(perf_labels)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("LocalCampus AI — Experiment A vs Experiment B", fontsize=12, fontweight="bold")
    fig.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def save_experiment_outputs(
    exp_a: ExperimentResult,
    exp_b: ExperimentResult | None = None,
    output_dir: Path = config.EVAL_RESULTS_DIR,
) -> dict[str, Path]:
    """Export evaluation results to CSV, multi-sheet Excel, and PNG chart."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    csv_a = output_dir / "experiment_a_results.csv"
    exp_a.results_df.to_csv(csv_a, index=False)
    saved["csv_a"] = csv_a

    xlsx_path = output_dir / "evaluation_report.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        exp_a.results_df.to_excel(writer, sheet_name="Experiment_A", index=False)
        pd.DataFrame([exp_a.summary]).to_excel(writer, sheet_name="Summary_A", index=False)

        if exp_b is not None:
            csv_b = output_dir / "experiment_b_results.csv"
            exp_b.results_df.to_csv(csv_b, index=False)
            saved["csv_b"] = csv_b

            exp_b.results_df.to_excel(writer, sheet_name="Experiment_B", index=False)
            build_comparison_table(exp_a, exp_b).to_excel(writer, sheet_name="Comparison", index=False)
            if exp_a.worst_failures or exp_b.worst_failures:
                worst_rows = exp_a.worst_failures + exp_b.worst_failures
                pd.DataFrame(worst_rows).to_excel(writer, sheet_name="Worst_Failures", index=False)

    saved["xlsx"] = xlsx_path

    if exp_b is not None:
        chart_path = output_dir / "experiment_comparison.png"
        fig = generate_comparison_chart(exp_a, exp_b, output_path=chart_path)
        plt.close(fig)
        saved["chart"] = chart_path

    return saved

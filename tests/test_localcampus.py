"""Comprehensive automated test suite for LocalCampus AI.

Covers:
- PDF extraction (including 40+ page documents)
- Exact 1-indexed page-number preservation
- Empty & scanned PDF detection (OCR warning, never silently dropped)
- Chunk creation, overlap, and provenance metadata
- FAISS CPU vector store build, cosine retrieval, and disk caching
- Grounded prompt construction & citation structure
- Unanswerable question refusal behavior
- Evaluation metrics, worst-failure analysis, Experiment A vs B comparison, charts & export
- Research CSV/template integrity (25 universities, 25 template questions)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pymupdf as fitz
import pytest

import config
from modules.pdf_processor import clean_extracted_text, extract_pdf
from modules.text_chunker import chunk_document, chunk_text_with_overlap
from modules.vector_store import FAISSVectorStore
from modules.rag_pipeline import RAGPipeline, build_grounded_prompt, build_or_load_index
from modules.local_llm import LLMResponse, format_qwen_chat_prompt, get_llm_status
from modules.metrics import (
    PeakRAMTracker,
    compute_evaluation_summary,
    identify_worst_failures,
    judge_answer,
)
from modules.evaluator import (
    build_comparison_table,
    generate_comparison_chart,
    load_questions_csv,
    run_single_experiment,
    save_experiment_outputs,
)


# ---------------------------------------------------------------------------
# Helpers for deterministic synthetic PDFs and embeddings (no network needed)
# ---------------------------------------------------------------------------
def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a valid PDF in memory with one string per page."""
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            rect = fitz.Rect(50, 50, page.rect.width - 50, page.rect.height - 50)
            page.insert_textbox(rect, text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _keyword_embed(texts: list[str]) -> np.ndarray:
    """Fast deterministic bag-of-keywords embedding for unit-testing FAISS logic."""
    vocab = [
        "attendance", "exam", "credits", "scholarship", "library",
        "hostel", "tuition", "internship", "python", "grading",
        "minimum", "percent", "deadline", "semester", "policy",
        "mars", "weather", "banana",
    ]
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        for j, word in enumerate(vocab):
            if word in low:
                mat[i, j] += low.count(word) + 1.0
        norm = np.linalg.norm(mat[i])
        if norm > 0:
            mat[i] /= norm
    return mat


class _StubLLM:
    """Deterministic stub local LLM used strictly inside unit tests."""

    def __init__(self, reply: str = "") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str, **_kwargs) -> LLMResponse:
        self.calls.append((system_prompt, user_prompt))
        if self.reply:
            text = self.reply
        else:
            text = "Minimum attendance is 75 percent [Page 2]."
        return LLMResponse(text=text, backend="stub-local-test", elapsed_seconds=0.05)


# ---------------------------------------------------------------------------
# 1. PDF extraction & page-number preservation tests
# ---------------------------------------------------------------------------
def test_clean_extracted_text_normalizes_hyphens_and_spaces():
    raw = "The algo-\nrithm uses   multiple\u00a0spaces.\r\n\r\n\r\nNext line."
    cleaned = clean_extracted_text(raw)
    assert "algorithm" in cleaned
    assert "multiple spaces" in cleaned
    assert "\r" not in cleaned
    assert "\n\n\n" not in cleaned


def test_extract_pdf_preserves_page_numbers_and_supports_40_plus_pages():
    pages = [
        f"Academic Handbook Section {i}: Important policy details about semester {i} requirements."
        for i in range(1, 45)
    ]
    pdf_bytes = _make_pdf_bytes(pages)
    doc = extract_pdf(pdf_bytes, document_name="handbook_44p.pdf")

    assert doc.document_name == "handbook_44p.pdf"
    assert doc.page_count == 44
    assert doc.non_empty_page_count == 44
    assert doc.likely_scanned is False
    assert doc.pages[0].page_number == 1
    assert doc.pages[43].page_number == 44
    assert "Section 17" in doc.pages[16].cleaned_text


def test_extract_pdf_tracks_empty_pages_and_warns():
    pages = [
        "Page one contains enough valid text about university grading rules and credits.",
        "",  # Intentionally empty
        "Page three contains details about library opening hours and borrowing limits.",
        "",  # Intentionally empty
    ]
    doc = extract_pdf(_make_pdf_bytes(pages), document_name="mixed.pdf")
    assert doc.page_count == 4
    assert doc.empty_page_numbers == [2, 4]
    assert len(doc.warnings) >= 1
    assert "2" in doc.warnings[0] and "4" in doc.warnings[0]


def test_extract_pdf_detects_scanned_document():
    doc = extract_pdf(_make_pdf_bytes(["", "", ""]), document_name="scanned.pdf")
    assert doc.likely_scanned is True
    assert doc.non_empty_page_count == 0
    assert any("OCR" in w for w in doc.warnings)


def test_extract_pdf_rejects_invalid_bytes():
    with pytest.raises(ValueError):
        extract_pdf(b"not a real pdf", document_name="broken.pdf")


# ---------------------------------------------------------------------------
# 2. Chunk creation & metadata preservation tests
# ---------------------------------------------------------------------------
def test_chunk_text_with_overlap_validation_and_progress():
    sample = ("Sentence number one explains policy. " * 40).strip()
    pieces = chunk_text_with_overlap(sample, chunk_size=200, chunk_overlap=50)
    assert len(pieces) > 3
    for text, start, end in pieces:
        assert text
        assert 0 <= start < end <= len(sample)

    with pytest.raises(ValueError):
        chunk_text_with_overlap(sample, chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        chunk_text_with_overlap(sample, chunk_size=0, chunk_overlap=0)


def test_chunk_document_preserves_page_and_doc_metadata():
    pages = [
        "Attendance policy states students must maintain 75 percent attendance every semester. " * 8,
        "",  # empty page skipped from chunks (already tracked in empty_page_numbers)
        "Scholarship policy covers merit awards for high grading performance across credits. " * 8,
    ]
    doc = extract_pdf(_make_pdf_bytes(pages), document_name="policy.pdf")
    chunks = chunk_document(doc, chunk_size=260, chunk_overlap=40)

    assert len(chunks) >= 4
    page_nums = {c.page_number for c in chunks}
    assert page_nums == {1, 3}
    assert all(c.document_name == "policy.pdf" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


# ---------------------------------------------------------------------------
# 3. FAISS retrieval & caching tests
# ---------------------------------------------------------------------------
def test_faiss_vector_store_search_and_save_load(tmp_path: Path):
    pages = [
        "Library policy allows borrowing five books for fourteen days.",
        "Attendance minimum requirement is 75 percent to sit for final exam.",
        "Hostel policy specifies quiet hours starting after ten pm every night.",
    ]
    doc = extract_pdf(_make_pdf_bytes(pages), document_name="rules.pdf")
    chunks = chunk_document(doc, chunk_size=400, chunk_overlap=50)
    embs = _keyword_embed([c.text for c in chunks])

    store = FAISSVectorStore()
    store.build(chunks, embs)
    assert store.count == len(chunks)

    q_vec = _keyword_embed(["What is the minimum attendance percent for the exam?"])
    results = store.search(q_vec, top_k=2)
    assert len(results) == 2
    assert results[0].chunk.page_number == 2
    assert results[0].score > results[1].score

    # Roundtrip persistence
    store.save(tmp_path / "idx")
    loaded = FAISSVectorStore.load(tmp_path / "idx")
    assert loaded is not None
    assert loaded.count == store.count
    loaded_res = loaded.search(q_vec, top_k=1)
    assert loaded_res[0].chunk.page_number == 2


# ---------------------------------------------------------------------------
# 4. Prompt construction, citations, and unanswerable questions
# ---------------------------------------------------------------------------
def test_prompt_construction_includes_page_headers_and_refusal_rule():
    pages = ["Minimum attendance is 75 percent per semester for all students."]
    doc = extract_pdf(_make_pdf_bytes(pages), document_name="rules.pdf")
    chunks = chunk_document(doc, chunk_size=400, chunk_overlap=40)
    store = FAISSVectorStore()
    store.build(chunks, _keyword_embed([c.text for c in chunks]))
    results = store.search(_keyword_embed(["attendance"]), top_k=1)

    prompt = build_grounded_prompt("What is the attendance rule?", results)
    assert "rules.pdf" in prompt
    assert "Page 1" in prompt
    assert config.NOT_FOUND_MESSAGE in prompt
    assert "What is the attendance rule?" in prompt


def test_rag_pipeline_answer_and_citations():
    pages = [
        "Library hours are 8am to 9pm on weekdays across campus.",
        "Minimum attendance is 75 percent to qualify for the semester exam.",
    ]
    doc = extract_pdf(_make_pdf_bytes(pages), document_name="guide.pdf")
    store, _chunks, _cached = build_or_load_index(
        doc, chunk_size=400, chunk_overlap=40, embed_fn=_keyword_embed
    )
    stub = _StubLLM()
    pipeline = RAGPipeline(vector_store=store, document=doc, llm=stub, min_relevance_score=0.25)

    ans = pipeline.answer_question(
        "What is the minimum attendance percent for the exam?",
        top_k=2,
        query_embed_fn=lambda q: _keyword_embed([q]),
    )
    assert "75 percent" in ans.answer
    assert ans.not_found is False
    assert len(ans.citations) == 2
    assert ans.citations[0].page_number == 2
    assert ans.citations[0].document_name == "guide.pdf"
    assert ans.citations[0].chunk_id
    assert len(stub.calls) == 1


def test_rag_pipeline_refuses_unanswerable_before_llm_call():
    pages = ["Minimum attendance is 75 percent to qualify for the semester exam."]
    doc = extract_pdf(_make_pdf_bytes(pages), document_name="guide.pdf")
    store, _chunks, _cached = build_or_load_index(
        doc, chunk_size=400, chunk_overlap=40, embed_fn=_keyword_embed
    )
    stub = _StubLLM(reply="SHOULD NOT BE CALLED")
    pipeline = RAGPipeline(vector_store=store, document=doc, llm=stub, min_relevance_score=0.35)

    ans = pipeline.answer_question(
        "What is the weather forecast on Mars?",
        top_k=1,
        query_embed_fn=lambda q: _keyword_embed([q]),
    )
    assert ans.answer == config.NOT_FOUND_MESSAGE
    assert ans.not_found is True
    assert ans.backend == "retrieval-threshold-guard"
    assert len(stub.calls) == 0


def test_qwen_chat_prompt_and_llm_status():
    prompt = format_qwen_chat_prompt("SYS", "USR")
    assert "<|im_start|>system\nSYS<|im_end|>" in prompt
    assert "<|im_start|>user\nUSR<|im_end|>" in prompt
    assert prompt.endswith("<|im_start|>assistant\n")
    status = get_llm_status()
    assert "ready" in status and "active_backend" in status


# ---------------------------------------------------------------------------
# 5. Evaluation metrics, worst failures, comparison & export tests
# ---------------------------------------------------------------------------
def test_judge_answer_and_summary_metrics():
    c1, h1, _ = judge_answer("Easy", "75 percent attendance", "Minimum attendance is 75 percent.", "Minimum attendance is 75 percent.")
    assert (c1, h1) == ("Correct", "No")

    c2, h2, _ = judge_answer("Unanswerable", config.NOT_FOUND_MESSAGE, config.NOT_FOUND_MESSAGE, "unrelated")
    assert (c2, h2) == ("Correct", "No")

    c3, h3, _ = judge_answer("Unanswerable", config.NOT_FOUND_MESSAGE, "It costs 500 dollars per year.", "unrelated")
    assert (c3, h3) == ("Incorrect", "Yes")

    df = pd.DataFrame([
        {"Question ID": "Q1", "Difficulty": "Easy", "Question": "a", "Expected answer": "x", "Actual answer": "x", "Source page": "1", "Correctness": "Correct", "Hallucination status": "No", "Response time": 1.0},
        {"Question ID": "Q2", "Difficulty": "Hard", "Question": "b", "Expected answer": "y", "Actual answer": config.NOT_FOUND_MESSAGE, "Source page": "2", "Correctness": "Incorrect", "Hallucination status": "No", "Response time": 2.0},
        {"Question ID": "Q3", "Difficulty": "Unanswerable", "Question": "c", "Expected answer": config.NOT_FOUND_MESSAGE, "Actual answer": "Invented answer", "Source page": "3", "Correctness": "Incorrect", "Hallucination status": "Yes", "Response time": 3.0},
    ])

    summary = compute_evaluation_summary(df, peak_ram_mb=512.0)
    assert summary["total_questions"] == 3
    assert summary["correct_answers"] == 1
    assert summary["incorrect_answers"] == 2
    assert summary["hallucinations"] == 1
    assert summary["easy_accuracy"] == 100.0
    assert summary["hard_accuracy"] == 0.0
    assert summary["unanswerable_rejection_accuracy"] == 0.0
    assert summary["avg_response_time"] == 2.0
    assert summary["peak_ram_mb"] == 512.0

    worst = identify_worst_failures(df, top_n=2)
    assert len(worst) == 2
    assert worst[0]["Question ID"] == "Q3"  # Hallucination prioritized first
    assert worst[0]["Recommendation"]


def test_experiment_runner_comparison_chart_and_exports(tmp_path: Path):
    pages = [
        "Minimum attendance requirement is 75 percent for final semester exam eligibility.",
        "Scholarship deadline is October 15 each academic year for merit policy applicants.",
    ]
    doc = extract_pdf(_make_pdf_bytes(pages), document_name="eval_doc.pdf")
    q_df = pd.DataFrame([
        {"Question ID": "Q01", "Difficulty": "Easy", "Question": "What is the minimum attendance percent for the exam?", "Expected answer": "75 percent attendance"},
        {"Question ID": "Q02", "Difficulty": "Unanswerable", "Question": "What is the weather forecast on Mars?", "Expected answer": config.NOT_FOUND_MESSAGE},
    ])

    stub = _StubLLM()
    exp_a = run_single_experiment(
        name="Experiment A", document=doc, questions_df=q_df,
        chunk_size=500, chunk_overlap=50, top_k=2, llm=stub,
        embed_fn=_keyword_embed, query_embed_fn=lambda q: _keyword_embed([q]),
    )
    exp_b = run_single_experiment(
        name="Experiment B", document=doc, questions_df=q_df,
        chunk_size=250, chunk_overlap=50, top_k=2, llm=stub,
        embed_fn=_keyword_embed, query_embed_fn=lambda q: _keyword_embed([q]),
    )

    comp = build_comparison_table(exp_a, exp_b)
    assert len(comp) == 10
    assert "Delta (B - A)" in comp.columns

    saved = save_experiment_outputs(exp_a, exp_b, output_dir=tmp_path)
    assert saved["csv_a"].exists()
    assert saved["csv_b"].exists()
    assert saved["xlsx"].exists()
    assert saved["chart"].exists()

    with PeakRAMTracker(interval_seconds=0.05) as tracker:
        _ = [0] * 1000
    assert tracker.peak_mb > 0


# ---------------------------------------------------------------------------
# 6. Research & evaluation template deliverables integrity tests
# ---------------------------------------------------------------------------
def test_questions_template_has_10_easy_10_hard_5_unanswerable():
    df = load_questions_csv(config.QUESTIONS_TEMPLATE_PATH)
    assert len(df) == 25
    counts = df["Difficulty"].astype(str).str.strip().str.lower().value_counts().to_dict()
    assert counts.get("easy") == 10
    assert counts.get("hard") == 10
    assert counts.get("unanswerable") == 5


def test_university_research_dataset_integrity():
    df = pd.read_csv(config.UNIVERSITY_CSV_PATH)
    assert len(df) == 25
    score_cols = [
        "Academic & Engineering Reputation (20)",
        "AI & ML Programmes (20)",
        "Research & Innovation (15)",
        "Computing Infrastructure (15)",
        "Placement & Industry Connections (15)",
        "Digital Learning & AI Readiness (15)",
    ]
    computed = df[score_cols].sum(axis=1)
    assert (computed == df["Total Score (100)"]).all()
    assert df["Total Score (100)"].between(0, 100).all()
    assert df["Website"].str.startswith("https://").all()
    assert df["Evidence URL 1"].str.startswith("https://").all()
    assert df["University Name"].nunique() == 25

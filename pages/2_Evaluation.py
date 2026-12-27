"""Page 2: Part B Evaluation Dashboard (Experiment A vs Experiment B)."""

from __future__ import annotations

from io import BytesIO
import pandas as pd
import streamlit as st

import config
from modules.evaluator import (
    build_comparison_table,
    generate_comparison_chart,
    load_questions_csv,
    run_single_experiment,
    save_experiment_outputs,
)
from modules.local_llm import LocalLLM, LocalLLMError, get_llm_status
from modules.ui_helpers import apply_theme, render_sidebar_system_status

st.set_page_config(
    page_title=f"Evaluation — {config.APP_NAME}",
    page_icon="📊",
    layout="wide",
)

apply_theme()
render_sidebar_system_status()

st.title("📊 Part B — Evaluation Dashboard")
st.caption(
    "Compare Experiment A (baseline retrieval) vs Experiment B (changed chunk size ONLY). "
    "All metrics are computed strictly from real local model runs — zero fabricated numbers."
)

# ---------------------------------------------------------------------------
# 1. Load or upload 25-question test set
# ---------------------------------------------------------------------------
st.markdown("### 1. Evaluation Questions (25 questions: 10 easy, 10 hard, 5 unanswerable)")

doc = st.session_state.get("processed_doc")
if doc is None:
    st.warning(
        "No PDF is currently uploaded in **Document Chat**. "
        "Below is the **blank evaluation template** (`evaluation/questions_template.csv`). "
        "Document-specific questions and expected answers must be filled in after uploading your source PDF."
    )
else:
    st.success(f"Active PDF ready for evaluation: **{doc.document_name}** ({doc.page_count} pages)")

q_source = st.file_uploader(
    "Optional: Upload a custom filled questions CSV",
    type=["csv"],
    help="Required columns: Question ID, Difficulty, Question, Expected answer",
)

try:
    if q_source is not None:
        questions_df = pd.read_csv(q_source)
    else:
        questions_df = load_questions_csv(config.QUESTIONS_TEMPLATE_PATH)
except Exception as exc:
    st.error(f"Could not read questions CSV: {exc}")
    st.stop()

# Show count summary by difficulty
if "Difficulty" in questions_df.columns:
    counts = questions_df["Difficulty"].astype(str).str.strip().str.lower().value_counts().to_dict()
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Total Questions", len(questions_df))
    mc2.metric("Easy", counts.get("easy", 0))
    mc3.metric("Hard", counts.get("hard", 0))
    mc4.metric("Unanswerable", counts.get("unanswerable", 0))

edited_questions_df = st.data_editor(
    questions_df,
    use_container_width=True,
    num_rows="dynamic",
    height=300,
)

# Download template button
template_bytes = edited_questions_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download Current Questions CSV",
    data=template_bytes,
    file_name="evaluation_questions.csv",
    mime="text/csv",
)

# ---------------------------------------------------------------------------
# 2. Configure & Run Experiment A vs Experiment B
# ---------------------------------------------------------------------------
st.markdown("### 2. Controlled Experiment Setup")
st.caption("Per assignment rules, Experiment B changes **ONLY chunk size**. Model, prompt, overlap, top-k, and questions remain identical.")

col_a, col_b, col_shared = st.columns(3)
with col_a:
    chunk_a = st.number_input("Experiment A chunk size (baseline)", min_value=200, max_value=2500, value=config.DEFAULT_CHUNK_SIZE, step=50)
with col_b:
    chunk_b = st.number_input("Experiment B chunk size (modified)", min_value=200, max_value=2500, value=config.EXPERIMENT_B_CHUNK_SIZE, step=50)
with col_shared:
    max_ov = max(0, min(chunk_a, chunk_b) - 50)
    shared_overlap = st.number_input("Shared chunk overlap", min_value=0, max_value=max_ov, value=min(config.DEFAULT_CHUNK_OVERLAP, max_ov), step=25)
    shared_top_k = st.number_input("Shared top-k", min_value=1, max_value=10, value=config.DEFAULT_TOP_K, step=1)

llm_status = get_llm_status()
blank_count = int(
    edited_questions_df["Question"].astype(str).str.contains(r"\[", regex=True).sum()
) if "Question" in edited_questions_df.columns else 0

if blank_count > 0:
    st.info(
        f"Note: {blank_count} row(s) still look like template placeholders (containing `[...]`). "
        "Replace them with real questions from your uploaded PDF before running the final benchmark."
    )

run_btn = st.button("🚀 Run Experiment A & Experiment B (Real Local Inference)", type="primary", use_container_width=True)

if run_btn:
    if doc is None:
        st.error("Please upload a PDF on the **Document Chat** page first.")
    elif not llm_status["ready"]:
        st.error(
            f"Local LLM is not ready ({llm_status['active_backend']}). "
            "Run `bash scripts/download_model.sh` to download Qwen2.5-3B-Instruct Q4_K_M."
        )
    elif chunk_a == chunk_b:
        st.error("Experiment B must use a DIFFERENT chunk size from Experiment A.")
    else:
        progress_bar = st.progress(0.0, text="Starting evaluation...")
        status_text = st.empty()
        total_steps = len(edited_questions_df) * 2

        def _make_cb(offset: int):
            def _cb(cur: int, _tot: int, msg: str) -> None:
                progress_bar.progress((offset + cur) / max(1, total_steps), text=msg)
                status_text.caption(msg)
            return _cb

        try:
            llm = LocalLLM()
            exp_a = run_single_experiment(
                name="Experiment A",
                document=doc,
                questions_df=edited_questions_df,
                chunk_size=int(chunk_a),
                chunk_overlap=int(shared_overlap),
                top_k=int(shared_top_k),
                llm=llm,
                progress_callback=_make_cb(0),
            )
            exp_b = run_single_experiment(
                name="Experiment B",
                document=doc,
                questions_df=edited_questions_df,
                chunk_size=int(chunk_b),
                chunk_overlap=int(shared_overlap),
                top_k=int(shared_top_k),
                llm=llm,
                progress_callback=_make_cb(len(edited_questions_df)),
            )
            saved_paths = save_experiment_outputs(exp_a, exp_b)
            st.session_state["eval_exp_a"] = exp_a
            st.session_state["eval_exp_b"] = exp_b
            st.session_state["eval_saved_paths"] = saved_paths
            progress_bar.progress(1.0, text="Evaluation complete!")
            status_text.success(f"Saved results to `{config.EVAL_RESULTS_DIR}`")
        except LocalLLMError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")

# ---------------------------------------------------------------------------
# 3. Results Dashboard (shown only after a real run or uploaded results CSV)
# ---------------------------------------------------------------------------
st.markdown("### 3. Results Dashboard")

exp_a = st.session_state.get("eval_exp_a")
exp_b = st.session_state.get("eval_exp_b")

if exp_a is None or exp_b is None:
    st.info(
        "No evaluation run completed in this session yet. "
        "Upload a PDF, fill in the 25 questions above, and click **Run Experiment A & Experiment B** "
        "to generate real accuracy, latency, RAM, and chart results."
    )
else:
    st.markdown("#### Summary KPIs (Experiment B — Modified Chunk Size)")
    sa, sb = exp_a.summary, exp_b.summary
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Questions Tested", sb["total_questions"])
    k2.metric("Correct Answers", sb["correct_answers"], delta=sb["correct_answers"] - sa["correct_answers"])
    k3.metric("Incorrect Answers", sb["incorrect_answers"], delta=sb["incorrect_answers"] - sa["incorrect_answers"], delta_color="inverse")
    k4.metric("Hallucinations", sb["hallucinations"], delta=sb["hallucinations"] - sa["hallucinations"], delta_color="inverse")
    k5.metric("Avg Response Time", f"{sb['avg_response_time']:.2f}s", delta=f"{sb['avg_response_time'] - sa['avg_response_time']:+.2f}s", delta_color="inverse")
    k6.metric("Peak RAM", f"{sb['peak_ram_mb']:.0f} MB", delta=f"{sb['peak_ram_mb'] - sa['peak_ram_mb']:+.0f} MB", delta_color="inverse")

    st.markdown("#### Before vs After Comparison Table")
    comp_df = build_comparison_table(exp_a, exp_b)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("#### Performance Comparison Charts")
    fig = generate_comparison_chart(exp_a, exp_b)
    st.pyplot(fig)

    st.markdown("#### Three Worst Failures & Improvement Recommendations")
    worst = exp_a.worst_failures + exp_b.worst_failures
    if not worst:
        st.success("Zero failures recorded across both experiments!")
    else:
        for item in worst[:3]:
            with st.expander(f"{item['Question ID']} ({item['Difficulty']}) — Hallucination: {item['Hallucination status']}"):
                st.write(f"**Question:** {item['Question']}")
                st.write(f"**Expected answer:** {item['Expected answer']}")
                st.write(f"**Actual answer:** {item['Actual answer']}")
                st.write(f"**Source page:** {item['Source page']}")
                st.info(f"**Recommendation:** {item['Recommendation']}")

    st.markdown("#### Detailed Results & Export")
    tab_a, tab_b = st.tabs([f"{exp_a.name} (chunk={exp_a.chunk_size})", f"{exp_b.name} (chunk={exp_b.chunk_size})"])
    with tab_a:
        st.dataframe(exp_a.results_df, use_container_width=True)
    with tab_b:
        st.dataframe(exp_b.results_df, use_container_width=True)

    # Downloads: CSV and Excel
    dl1, dl2, dl3 = st.columns(3)
    dl1.download_button(
        "⬇️ Download Experiment A (CSV)",
        data=exp_a.results_df.to_csv(index=False).encode("utf-8"),
        file_name="experiment_a_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
    dl2.download_button(
        "⬇️ Download Experiment B (CSV)",
        data=exp_b.results_df.to_csv(index=False).encode("utf-8"),
        file_name="experiment_b_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
    xlsx_buf = BytesIO()
    with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
        exp_a.results_df.to_excel(writer, sheet_name="Experiment_A", index=False)
        exp_b.results_df.to_excel(writer, sheet_name="Experiment_B", index=False)
        comp_df.to_excel(writer, sheet_name="Comparison", index=False)
    dl3.download_button(
        "⬇️ Download Full Report (Excel)",
        data=xlsx_buf.getvalue(),
        file_name="evaluation_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

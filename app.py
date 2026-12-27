"""LocalCampus AI — Main Dashboard & Home Page.

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

import os

# Guard against OpenMP thread-pool collisions between torch, faiss-cpu, and llama.cpp
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st

import config
from modules.local_llm import get_llm_status
from modules.metrics import get_system_ram_snapshot
from modules.ui_helpers import apply_theme, render_sidebar_system_status

st.set_page_config(
    page_title=f"{config.APP_NAME} — Local PDF Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()
render_sidebar_system_status()

# Hero banner
st.markdown(
    f"""
    <div class="lc-hero">
      <h1>🎓 {config.APP_NAME}</h1>
      <p>{config.APP_TAGLINE} — powered by Qwen2.5-3B-Instruct (Q4_K_M), all-MiniLM-L6-v2, and FAISS CPU.</p>
      <div style="margin-top: 0.9rem;">
        <span class="lc-badge" style="background: rgba(255,255,255,0.2); color: #FFFFFF;">100% On-Device</span>
        <span class="lc-badge" style="background: rgba(255,255,255,0.2); color: #FFFFFF;">Zero Cloud APIs</span>
        <span class="lc-badge" style="background: rgba(255,255,255,0.2); color: #FFFFFF;">Grounded Citations</span>
        <span class="lc-badge" style="background: rgba(255,255,255,0.2); color: #FFFFFF;">CPU Optimized (16 GB RAM)</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Live status metrics row
llm_info = get_llm_status()
ram = get_system_ram_snapshot()
doc_loaded = st.session_state.get("processed_doc")

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric(
        "Local LLM Status",
        "Ready" if llm_info["ready"] else "Setup Needed",
        delta=f"{llm_info['model_size_gb']:.2f} GB GGUF" if llm_info["model_exists"] else "Model missing",
    )
with c2:
    st.metric(
        "System RAM Available",
        f"{ram['available_gb']:.1f} GB",
        delta=f"of {ram['total_gb']:.1f} GB total",
    )
with c3:
    st.metric(
        "Active Document",
        doc_loaded.document_name if doc_loaded else "None",
        delta=f"{doc_loaded.page_count} pages" if doc_loaded else "Upload in Chat",
    )
with c4:
    st.metric(
        "Retrieval Engine",
        "FAISS CPU",
        delta="all-MiniLM-L6-v2",
    )

st.markdown("### Workspace Modules")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
        <div class="lc-card">
          <h3>💬 Document Chat</h3>
          <p class="lc-muted">
            Upload PDFs (40+ pages supported), configure chunking, detect scanned pages,
            and ask strictly grounded questions with exact page citations and relevance scores.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Document Chat", type="primary", use_container_width=True):
        st.switch_page("pages/1_Document_Chat.py")

with col2:
    st.markdown(
        """
        <div class="lc-card">
          <h3>📊 Part B Evaluation</h3>
          <p class="lc-muted">
            Run 25-question benchmarks comparing Experiment A (baseline) vs Experiment B
            (chunk size change only). Track accuracy, hallucinations, latency, peak RAM, and worst failures.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Evaluation Dashboard", use_container_width=True):
        st.switch_page("pages/2_Evaluation.py")

with col3:
    st.markdown(
        """
        <div class="lc-card">
          <h3>🏛️ University Research</h3>
          <p class="lc-muted">
            Explore 25 real Indian private universities scored out of 100 across 6 transparent
            rubric dimensions with public source URLs, rankings, and top-five analysis.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open University Research", use_container_width=True):
        st.switch_page("pages/3_University_Research.py")

st.markdown("### How LocalCampus AI Works")
st.markdown(
    """
    <div class="lc-card">
      <ol style="margin: 0; padding-left: 1.25rem; line-height: 1.8;">
        <li><strong>Page-by-Page Extraction (PyMuPDF):</strong> Extracts text while strictly keeping exact 1-indexed page numbers and flagging empty or scanned pages.</li>
        <li><strong>Overlapping Chunking:</strong> Splits text within each page using your configured chunk size and overlap so citations never blend pages.</li>
        <li><strong>Local Embeddings & FAISS CPU Index:</strong> Encodes chunks with <code>all-MiniLM-L6-v2</code> and caches the index on disk for fast reopening.</li>
        <li><strong>Grounded Local Generation (Qwen2.5-3B-Instruct Q4_K_M):</strong> Answers strictly from retrieved evidence or says <em>"I could not find this information in the uploaded document."</em></li>
      </ol>
    </div>
    """,
    unsafe_allow_html=True,
)

# Setup warning if GGUF model isn't downloaded yet
if not llm_info["ready"]:
    st.info(
        "**First-time setup note:** No local GGUF model or backend is ready yet. "
        "LocalCampus AI never silently switches to cloud APIs. To enable local Qwen2.5-3B-Instruct inference:\n\n"
        "```bash\nbash scripts/download_model.sh\n```\n\n"
        "You can still upload PDFs, inspect extraction/scanned-page warnings, build FAISS indexes, "
        "review university research, and prepare your evaluation CSV immediately."
    )

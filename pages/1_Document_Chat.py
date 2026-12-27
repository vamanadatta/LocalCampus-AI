"""Page 1: Document Upload, Indexing, and Grounded Local PDF Chatbot."""

from __future__ import annotations

import streamlit as st

import config
from modules.embeddings import get_embedding_model
from modules.local_llm import LocalLLM, LocalLLMError, get_llm_status
from modules.pdf_processor import extract_pdf
from modules.rag_pipeline import RAGPipeline, build_or_load_index
from modules.ui_helpers import apply_theme, render_sidebar_system_status

st.set_page_config(
    page_title=f"Document Chat — {config.APP_NAME}",
    page_icon="💬",
    layout="wide",
)

apply_theme()
render_sidebar_system_status()


@st.cache_resource(show_spinner=False)
def _cached_local_llm() -> LocalLLM:
    """Return a single cached LocalLLM handle (avoids duplicate model loads)."""
    return LocalLLM()


@st.cache_resource(show_spinner=False)
def _cached_embedding_warmup():
    """Warm up and cache the SentenceTransformer embedding model once."""
    return get_embedding_model(config.EMBEDDING_MODEL_NAME)


def _process_uploaded_pdf(
    pdf_bytes: bytes,
    filename: str,
    chunk_size: int,
    chunk_overlap: int,
    force_reindex: bool = False,
) -> None:
    """Extract PDF text, chunk with page metadata, and build/load FAISS index."""
    with st.status(f"Processing '{filename}'...", expanded=True) as status:
        st.write("1/3 Extracting text page-by-page with PyMuPDF...")
        doc = extract_pdf(pdf_bytes, document_name=filename)
        st.write(
            f"Extracted **{doc.non_empty_page_count}/{doc.page_count}** readable pages "
            f"({doc.total_characters:,} alphanumeric characters)."
        )

        if doc.empty_page_numbers:
            st.warning(
                f"Detected {len(doc.empty_page_numbers)} empty/low-text page(s): "
                f"{doc.empty_page_numbers[:15]}"
            )

        if doc.likely_scanned:
            status.update(label="Scanned PDF detected — OCR required", state="error")
            st.session_state["processed_doc"] = doc
            st.session_state["rag_pipeline"] = None
            st.session_state["chunk_count"] = 0
            st.session_state["index_config"] = (chunk_size, chunk_overlap)
            return

        st.write("2/3 Loading local embedding model (`all-MiniLM-L6-v2`) on CPU...")
        _cached_embedding_warmup()

        st.write(
            f"3/3 Chunking (size={chunk_size}, overlap={chunk_overlap}) and indexing with FAISS..."
        )
        store, chunks, from_cache = build_or_load_index(
            doc,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force_reindex=force_reindex,
        )

        st.session_state["processed_doc"] = doc
        st.session_state["pdf_bytes"] = pdf_bytes
        st.session_state["pdf_name"] = filename
        st.session_state["chunk_count"] = len(chunks)
        st.session_state["index_config"] = (chunk_size, chunk_overlap)
        st.session_state["rag_pipeline"] = RAGPipeline(
            vector_store=store,
            document=doc,
            llm=_cached_local_llm(),
        )
        st.session_state["index_from_cache"] = from_cache

        if chunks:
            cache_note = " (loaded from disk cache)" if from_cache else " (freshly indexed & cached)"
            status.update(
                label=f"Ready! {len(chunks)} passages indexed across {doc.non_empty_page_count} pages{cache_note}.",
                state="complete",
            )
        else:
            status.update(label="No indexable text found in PDF.", state="error")


# ---------------------------------------------------------------------------
# Sidebar: Document Upload, Chunking Controls & Info Card
# ---------------------------------------------------------------------------
with st.sidebar:
    st.divider()
    st.markdown("##### 📄 Document Upload")
    uploaded_file = st.file_uploader(
        "Upload a PDF (40+ pages supported)",
        type=["pdf"],
        help="All PDF processing stays 100% local on your laptop.",
    )

    st.markdown("##### ⚙️ Retrieval Configuration")
    chunk_size = st.slider(
        "Chunk size (characters)",
        min_value=config.MIN_CHUNK_SIZE,
        max_value=config.MAX_CHUNK_SIZE,
        value=config.DEFAULT_CHUNK_SIZE,
        step=50,
    )
    max_overlap = min(chunk_size // 2, 500)
    default_ov = min(config.DEFAULT_CHUNK_OVERLAP, max_overlap)
    chunk_overlap = st.slider(
        "Chunk overlap (characters)",
        min_value=0,
        max_value=max_overlap,
        value=default_ov,
        step=25,
        help="Capped at 50% of chunk size (max 500) to avoid huge duplicate chunk indexes.",
    )
    top_k = st.slider("Retrieved passages (top-k)", min_value=1, max_value=10, value=config.DEFAULT_TOP_K)
    min_score = st.slider(
        "Min relevance score threshold",
        min_value=0.0,
        max_value=0.80,
        value=config.MIN_RELEVANCE_SCORE,
        step=0.05,
        help="Questions whose best matching passage falls below this score are refused safely.",
    )

    reindex_clicked = st.button("🔄 Re-index Current Document", use_container_width=True)
    clear_clicked = st.button("🗑️ Clear Conversation", use_container_width=True)

if clear_clicked:
    st.session_state["chat_history"] = []
    st.rerun()

# Initialize session state
st.session_state.setdefault("chat_history", [])
st.session_state.setdefault("processed_doc", None)
st.session_state.setdefault("rag_pipeline", None)

# Trigger processing when a new PDF is uploaded
if uploaded_file is not None:
    new_bytes = uploaded_file.getvalue()
    is_new_file = (
        st.session_state.get("pdf_name") != uploaded_file.name
        or st.session_state.get("pdf_bytes") != new_bytes
    )
    if is_new_file:
        try:
            _process_uploaded_pdf(new_bytes, uploaded_file.name, chunk_size, chunk_overlap, force_reindex=False)
            st.session_state["chat_history"] = []
        except ValueError as exc:
            st.error(f"PDF Upload Error: {exc}")
        except Exception as exc:
            st.error(f"Unexpected error while processing PDF: {exc}")

# Manual re-indexing
if reindex_clicked:
    if st.session_state.get("pdf_bytes"):
        try:
            _process_uploaded_pdf(
                st.session_state["pdf_bytes"],
                st.session_state["pdf_name"],
                chunk_size,
                chunk_overlap,
                force_reindex=True,
            )
        except Exception as exc:
            st.error(f"Re-indexing failed: {exc}")
    else:
        st.warning("Upload a PDF first before re-indexing.")

# Show active document card in sidebar
doc = st.session_state.get("processed_doc")
with st.sidebar:
    if doc is not None:
        st.divider()
        st.markdown("##### 📋 Active Document Info")
        st.write(f"**File:** `{doc.document_name}`")
        st.write(f"**Size:** {doc.file_size_mb:.2f} MB")
        st.write(f"**Pages:** {doc.page_count} ({doc.non_empty_page_count} with text)")
        st.write(f"**Passages indexed:** {st.session_state.get('chunk_count', 0)}")
        idx_cfg = st.session_state.get("index_config")
        if idx_cfg:
            st.caption(f"Chunking: size={idx_cfg[0]}, overlap={idx_cfg[1]}")
        if doc.empty_page_numbers:
            st.caption(f"Empty/low-text pages: {len(doc.empty_page_numbers)}")

# ---------------------------------------------------------------------------
# Main Chat Area
# ---------------------------------------------------------------------------
st.title("💬 Document Chat")
st.caption("Ask questions grounded strictly in your uploaded PDF. Every factual answer includes page citations.")

if doc is not None and doc.warnings:
    for warning_msg in doc.warnings:
        st.warning(warning_msg)

if doc is None:
    st.markdown(
        """
        <div class="lc-card">
          <h4>Upload a PDF in the sidebar to begin</h4>
          <p class="lc-muted">
            LocalCampus AI accepts academic handbooks, syllabi, policy PDFs, or research papers
            (including 40+ page documents). Text is extracted locally, empty/scanned pages are flagged,
            and embeddings are cached on disk.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

pipeline: RAGPipeline | None = st.session_state.get("rag_pipeline")
if pipeline is None or pipeline.vector_store.count == 0:
    st.error(
        "This document has no searchable text passages indexed. "
        "If it is a scanned/image-only PDF, run OCR first (e.g., `ocrmypdf input.pdf output.pdf`) "
        "and upload the OCR-processed file."
    )
    st.stop()

# Update dynamic relevance threshold
pipeline.min_relevance_score = min_score

# Suggested example questions
st.markdown("**Suggested questions:**")
suggested = [
    "What is the main topic and scope of this document?",
    "Summarize the key rules, policies, or requirements mentioned.",
    "List the important dates, deadlines, or credit requirements.",
    "What is the weather forecast for Mars next Tuesday?",  # Unanswerable test
]
btn_cols = st.columns(len(suggested))
selected_suggestion = None
for idx, (col, q_text) in enumerate(zip(btn_cols, suggested)):
    if col.button(q_text, key=f"sugg_{idx}", use_container_width=True):
        selected_suggestion = q_text

# Render existing chat history
for turn in st.session_state["chat_history"]:
    with st.chat_message("user"):
        st.markdown(turn["question"])

    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        meta_parts = [
            f"⏱️ {turn['response_time']:.2f}s",
            f"Top relevance: {turn['top_score']:.3f}",
            f"Backend: {turn['backend']}",
        ]
        st.caption(" • ".join(meta_parts))

        if turn["citations"]:
            with st.expander(f"📎 Source Citations ({len(turn['citations'])} passages inspected)"):
                for cit in turn["citations"]:
                    st.markdown(
                        f"""
                        <div class="lc-citation">
                          <strong>Rank #{cit.rank} • {cit.document_name} — Page {cit.page_number}</strong>
                          &nbsp;<span class="lc-badge">Score: {cit.score:.3f}</span>
                          <span class="lc-badge">{cit.chunk_id}</span>
                          <div style="margin-top: 0.45rem; white-space: pre-wrap;">{cit.text}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

# Question input form (provides explicit Ask button as requested)
with st.form("ask_form", clear_on_submit=True):
    q_col, b_col = st.columns([5, 1])
    question_input = q_col.text_input(
        "Ask a question about the uploaded PDF",
        value="",
        placeholder="e.g., What is the minimum attendance requirement?",
        label_visibility="collapsed",
    )
    ask_submitted = b_col.form_submit_button("Ask", type="primary", use_container_width=True)

active_question = selected_suggestion or (question_input.strip() if ask_submitted else "")

if active_question:
    llm_info = get_llm_status()
    with st.spinner("Searching document and generating grounded answer locally..."):
        try:
            rag_answer = pipeline.answer_question(active_question, top_k=top_k)
            st.session_state["chat_history"].append(
                {
                    "question": rag_answer.question,
                    "answer": rag_answer.answer,
                    "citations": rag_answer.citations,
                    "response_time": rag_answer.response_time_seconds,
                    "top_score": rag_answer.top_score,
                    "backend": rag_answer.backend,
                }
            )
            st.rerun()
        except LocalLLMError as exc:
            st.error(str(exc))
            if not llm_info["model_exists"]:
                st.info("Download the local model with: `bash scripts/download_model.sh`")
        except Exception as exc:
            st.error(f"Could not answer question: {exc}")

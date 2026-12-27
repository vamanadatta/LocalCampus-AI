# LocalCampus AI — Tools Used & Week-One Internship Plan (1-Page Template)

## Part 1: Tools & Technologies Used

| Category | Tool / Model | Why Chosen | Cost / License |
| :--- | :--- | :--- | :--- |
| Frontend UI | **Streamlit** | Fast, clean Python dashboard with multi-page navigation and caching | Free / Open Source |
| PDF Extraction | **PyMuPDF (`fitz`)** | Fast page-by-page extraction with exact page numbers & image detection | Free / Open Source |
| Embeddings | **`all-MiniLM-L6-v2` (Sentence Transformers)** | Compact (~90 MB), strong semantic retrieval on CPU | Free / Open Source |
| Vector Search | **FAISS CPU (`IndexFlatIP`)** | Exact cosine similarity on normalized vectors, low RAM footprint | Free / Open Source |
| Local LLM | **Qwen2.5-3B-Instruct (Q4_K_M GGUF)** | Runs locally on 16 GB RAM CPU laptop via `llama-cpp-python` or `llama.cpp` | Free / Open Weight |
| Evaluation & Charts | **Pandas, OpenPyXL, Matplotlib, psutil** | Real metric calculations, Excel/CSV exports, latency & peak RAM tracking | Free / Open Source |
| Testing | **pytest** | Automated unit & integration tests for extraction, chunking, RAG, and metrics | Free / Open Source |

**Hardware Profile:** Dell Latitude 5490 • 8th Gen Intel Core CPU • 16 GB RAM • Ubuntu Linux • No GPU • Zero paid/cloud APIs.

---

## Part 2: Week-One Internship Execution Plan

| Day | Focus | Concrete Deliverable | Success Criteria |
| :---: | :--- | :--- | :--- |
| **Day 1** | Environment & Data Discovery | Verify Python 3.13 venv, download Qwen2.5-3B Q4_K_M locally, gather 1–2 real campus PDFs (40+ pages). | App launches locally offline; PDF extracts cleanly without missing pages. |
| **Day 2** | Baseline RAG Benchmarking | Draft 25 real document-specific questions (10 easy, 10 hard, 5 unanswerable) and run **Experiment A**. | CSV/Excel saved with real answers, citations, latency, and peak RAM. |
| **Day 3** | Controlled Iteration | Run **Experiment B** (change ONLY chunk size), compare charts, and inspect the 3 worst failures. | Clear delta table + root-cause diagnosis written down. |
| **Day 4** | Retrieval & Guardrail Tuning | Test `min_relevance_score`, `top_k`, and OCR workflow on any scanned PDF pages. | Lower hallucination rate on unanswerable questions without hurting recall. |
| **Day 5** | Stakeholder Demo & Handoff | Rehearse 3-minute VC/CTO pitch, finalize university scoring notes, and document troubleshooting tips. | Live demo runs end-to-end under 10 minutes setup (excluding model download). |

## Open Questions / Blockers to Track
- `[ ]` Confirm final source PDF(s) to use for the official 25-question benchmark.
- `[ ]` Record actual laptop model download time and first-token latency on CPU.
- `[ ]` Validate top-5 university contacts/priorities with team lead before outreach.

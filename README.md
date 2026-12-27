# LocalCampus AI — Private, On-Device PDF Question Answering

**LocalCampus AI** is a lightweight, CPU-only, 100% local Retrieval-Augmented Generation (RAG) web application built for an AI & Data Science internship selection assignment.

It allows universities and students to upload PDFs (40+ pages supported), index them locally with FAISS, and ask grounded questions answered by a quantized local **Qwen2.5-3B-Instruct (Q4_K_M)** model — with **zero paid APIs**, **zero OpenAI calls**, and **zero cloud LLM dependencies**.

---

## Features

- **Modern Multi-Page SaaS Dashboard (Streamlit):** Blue/purple theme with Light & Dark mode toggle, live RAM monitor, and local LLM health indicator.
- **Robust PDF Processing (PyMuPDF):**
  - Supports 40+ page PDFs.
  - Preserves exact 1-indexed page numbers.
  - Reconstructs detected table rows with their column headers for retrieval.
  - Tracks empty/low-text pages (never silently ignored).
  - Detects likely scanned PDFs and explains when OCR is required (e.g., `ocrmypdf`).
- **Configurable Retrieval & Caching:**
  - Adjustable chunk size, chunk overlap, top-k, and relevance threshold.
  - Local `all-MiniLM-L6-v2` embeddings + exact cosine similarity via **FAISS CPU**.
  - Disk caching keyed by file hash + chunking config, plus manual **Re-index** button.
- **Strictly Grounded Local Chatbot:**
  - Expandable source citation cards with document name, exact page number, chunk ID, and similarity score.
  - Refuses unsupported questions with: *"I could not find this information in the uploaded document."*
  - Supports `llama-cpp-python` (primary) **and** a local `llama.cpp` CLI executable fallback.
- **Part B — Evaluation Dashboard:**
  - 25-question template (10 easy, 10 hard, 5 unanswerable).
  - Controlled **Experiment A vs Experiment B** (changes **only** chunk size).
  - Computes real accuracy, easy/hard/unanswerable breakdown, hallucination rate, avg latency, peak RAM (`psutil`), worst 3 failures + recommendations, comparison charts, and CSV/Excel exports.
- **Part C — Indian Private University Research:**
  - 25 real private & deemed universities scored out of 100 with public evidence URLs, NIRF 2025 references, CSV & formatted Excel downloads, and top-five analysis report.
- **Part D — Demo Support:**
  - 3-minute Vice Chancellor / CTO pitch script (`reports/demo_pitch_script.md`).
  - 1-page tools-used & week-one plan (`reports/tools_used_and_week1_plan.md`).

---

## Architecture

```
LocalCampus-AI/
├── app.py                        # Main Streamlit dashboard & overview
├── config.py                     # Central CPU-tuned settings & prompts
├── requirements.txt              # Lightweight dependencies
├── modules/
│   ├── pdf_processor.py          # PyMuPDF extraction, cleaning & OCR warnings
│   ├── text_chunker.py           # Page-preserving overlapping chunker
│   ├── embeddings.py             # Cached all-MiniLM-L6-v2 CPU embeddings
│   ├── vector_store.py           # FAISS CPU cosine-similarity index
│   ├── local_llm.py              # llama-cpp-python + llama.cpp CLI fallback
│   ├── rag_pipeline.py           # End-to-end grounded QA pipeline
│   ├── metrics.py                # Accuracy, hallucination, peak RAM, worst failures
│   ├── evaluator.py              # Experiment A vs B runner, Excel & charts
│   └── ui_helpers.py             # Light/dark SaaS CSS theme & sidebar status
├── pages/
│   ├── 1_Document_Chat.py        # Upload PDF & grounded chat UI
│   ├── 2_Evaluation.py           # Part B evaluation dashboard
│   └── 3_University_Research.py  # Part C 25-university research explorer
├── evaluation/
│   ├── questions_template.csv    # 25-question template (10 easy, 10 hard, 5 unanswerable)
│   └── results/                  # Saved real evaluation CSV/XLSX/PNG runs
├── research/
│   ├── university_scoring.csv    # 25 real Indian private universities dataset
│   └── university_scoring.xlsx   # Formatted multi-sheet Excel report
├── reports/
│   ├── top5_university_analysis.md
│   ├── demo_pitch_script.md
│   └── tools_used_and_week1_plan.md
├── scripts/
│   ├── download_model.sh         # Interactive Qwen2.5-3B Q4_K_M downloader
│   ├── run.sh                    # Launches Streamlit locally
│   ├── test_installation.sh      # Verifies packages, model & pytest
│   └── generate_research_xlsx.py # Regenerates Excel from university CSV
├── tests/
│   └── test_localcampus.py       # Automated pytest test suite
├── models/                       # Local GGUF model weights (ignored by git)
└── data/                         # Local caches (ignored by git)
```

---

## Hardware Requirements (Tested Profile)

- **OS:** Ubuntu Linux (22.04 / 24.04+)
- **CPU:** 8th Gen Intel Core or newer (AVX2 recommended; no GPU needed)
- **RAM:** 16 GB recommended (8 GB minimum for smaller PDFs)
- **Disk:** ~4 GB free (~2.0 GB for `Qwen2.5-3B-Instruct-Q4_K_M.gguf` + ~1.5 GB Python packages & embeddings)
- **Python:** 3.13 preferred (3.11+ supported)

---

## Quick Start (Under 10 Minutes, Excluding Model Download)

### 1. Create and activate a Python 3.13 virtual environment
```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies (CPU-only)
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note if `llama-cpp-python` fails to compile on your machine:**
> Try the prebuilt CPU wheel first:
> ```bash
> pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
> ```
> **Reliable fallback (no Python binding needed):**
> Compile or download the official `llama.cpp` CLI binary (`llama-cli` or `llama-completion`) and place it in your `PATH` or `models/llama.cpp/` (or set `export LLAMA_CPP_BINARY=/path/to/llama-cli`). `modules/local_llm.py` detects it automatically — **never** switching to cloud APIs.

### 3. Download the local GGUF model (one-time, ~2.0 GB)
The app will **never** download large model weights automatically without asking you. Run:
```bash
bash scripts/download_model.sh
```
This prompts for confirmation, checks free disk space, shows download progress, and saves `models/Qwen2.5-3B-Instruct-Q4_K_M.gguf`.

### 4. Launch LocalCampus AI
```bash
bash scripts/run.sh
```
Or directly:
```bash
source .venv/bin/activate
streamlit run app.py
```
Open **http://localhost:8501** in your browser. Once dependencies, the embedding model (`all-MiniLM-L6-v2`), and the GGUF model are downloaded, everything runs **offline without internet**.

---

## How to Use

### Uploading PDFs & Asking Questions
1. Go to **Document Chat** in the sidebar.
2. Upload any PDF (including 40+ page handbooks, syllabi, or policy manuals).
3. Adjust **Chunk size**, **Chunk overlap**, **top-k**, or **Min relevance score** if desired.
4. Click **Ask** (or try a suggested question).
5. Expand **Source Citations** under any answer to verify the exact PDF page number, chunk ID, text excerpt, and similarity score.
6. If a PDF is scanned/image-only, LocalCampus AI alerts you to run OCR first:
   ```bash
   sudo apt install ocrmypdf tesseract-ocr
   ocrmypdf input_scanned.pdf output_searchable.pdf
   ```

### Running Part B Evaluation (Experiment A vs Experiment B)
1. Upload your target PDF in **Document Chat**.
2. Open **Evaluation**.
3. Replace the placeholders in the 25-question table (`10 easy`, `10 hard`, `5 unanswerable`) with real questions & expected answers from your uploaded PDF (or upload a filled CSV).
4. Set **Experiment A chunk size** (baseline, e.g., `800`) and **Experiment B chunk size** (e.g., `400`). Overlap, top-k, model, prompt, and questions stay identical.
5. Click **Run Experiment A & Experiment B**.
6. Inspect KPIs, comparison table, charts, the 3 worst failures + recommendations, and download CSV/Excel reports.

### Interpreting Metrics
- **Answer Accuracy (%):** Percentage of all 25 questions answered correctly.
- **Easy / Hard Accuracy (%):** Breakdown showing whether failures happen on direct lookups or multi-step questions.
- **Unanswerable Rejection Accuracy (%):** Percentage of out-of-scope questions properly refused with *"I could not find this information in the uploaded document."*
- **Hallucination Rate (%):** Percentage of answers making unsupported claims outside retrieved evidence or answering unanswerable questions.
- **Avg Response Time (s):** Mean end-to-end retrieval + local CPU generation time per question.
- **Peak RAM (MB):** Highest process RSS memory sampled during the evaluation run via `psutil`.

---

## Verification & Automated Tests

Run the full diagnostic and pytest suite:
```bash
bash scripts/test_installation.sh
```
Tests cover PDF extraction, page-number preservation, scanned/empty page handling, chunk creation & overlap, embedding normalization, FAISS retrieval, grounded prompt construction, unanswerable refusal guard, citation metadata, and evaluation metric calculations.

---

## Troubleshooting

| Issue | Fix |
| :--- | :--- |
| `Local GGUF model not found` | Run `bash scripts/download_model.sh` and confirm `models/Qwen2.5-3B-Instruct-Q4_K_M.gguf` exists. |
| `llama-cpp-python` build error | Install CPU wheel (`--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`) or use a local `llama.cpp` binary via `LLAMA_CPP_BINARY`. |
| Slow CPU responses | Normal on 4-core CPU laptops (typically 5–25s per answer for Qwen2.5-3B). Lower `LOCALCAMPUS_MAX_TOKENS` (e.g. `256`) or `top_k` (e.g. `3`). |
| Scanned PDF warning | Run `ocrmypdf input.pdf output.pdf` and upload the OCR-enabled PDF. |
| High RAM usage | Close heavy browser tabs; avoid running other LLMs simultaneously. The app caches a single embedding model and single LLM instance. |
| `all-MiniLM-L6-v2` download offline | Run once while online so Sentence Transformers caches it under `~/.cache/huggingface/hub/`. Afterwards it works fully offline. |

---

## Privacy Disclaimer

Running AI locally on laptop or campus hardware significantly reduces external data exposure compared to sending confidential documents to third-party cloud APIs. However, no software guarantees absolute security — institutions should still apply standard IT controls (disk encryption, user access permissions, and device security policies).

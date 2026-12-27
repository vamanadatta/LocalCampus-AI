"""Central configuration for LocalCampus AI.

All defaults are tuned for a standard CPU-only laptop (e.g., Dell Latitude 5490,
8th Gen Intel Core, 16 GB RAM) with zero cloud API dependencies.
"""

from pathlib import Path
import os

# ---------------------------------------------------------------------------
# Project directories
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
CACHE_DIR = DATA_DIR / "cache"
EVAL_DIR = BASE_DIR / "evaluation"
EVAL_RESULTS_DIR = EVAL_DIR / "results"
RESEARCH_DIR = BASE_DIR / "research"
REPORTS_DIR = BASE_DIR / "reports"

for _dir in (MODELS_DIR, DATA_DIR, UPLOADS_DIR, CACHE_DIR, EVAL_DIR, EVAL_RESULTS_DIR, RESEARCH_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# App metadata
# ---------------------------------------------------------------------------
APP_NAME = "LocalCampus AI"
APP_TAGLINE = "Private, On-Device PDF Question Answering for Universities"
APP_VERSION = "1.0.0"

# Exact refusal string required when evidence is missing from the uploaded PDF
NOT_FOUND_MESSAGE = "I could not find this information in the uploaded document."

# ---------------------------------------------------------------------------
# Local LLM configuration (Qwen2.5-3B-Instruct Q4_K_M GGUF)
# ---------------------------------------------------------------------------
DEFAULT_MODEL_FILENAME = "Qwen2.5-3B-Instruct-Q4_K_M.gguf"
DEFAULT_MODEL_PATH = Path(
    os.environ.get("LOCALCAMPUS_MODEL_PATH", str(MODELS_DIR / DEFAULT_MODEL_FILENAME))
)
DEFAULT_MODEL_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/"
    "qwen2.5-3b-instruct-q4_k_m.gguf"
)

# Optional path to a compiled llama.cpp executable (fallback if llama-cpp-python fails)
LLAMA_CPP_BINARY = os.environ.get("LLAMA_CPP_BINARY", "")

# CPU-optimized inference defaults for 16 GB RAM laptops
LLM_CONTEXT_WINDOW = int(os.environ.get("LOCALCAMPUS_N_CTX", "4096"))
LLM_MAX_TOKENS = int(os.environ.get("LOCALCAMPUS_MAX_TOKENS", "384"))
LLM_TEMPERATURE = float(os.environ.get("LOCALCAMPUS_TEMPERATURE", "0.1"))
LLM_TOP_P = 0.9
LLM_REPEAT_PENALTY = 1.1
LLM_N_THREADS = int(os.environ.get("LOCALCAMPUS_N_THREADS", str(max(1, (os.cpu_count() or 4) - 2))))
LLM_N_BATCH = 256

# ---------------------------------------------------------------------------
# Embeddings & vector retrieval configuration
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 32

# Chunking defaults (measured in characters; approx. 4 chars ≈ 1 token)
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
MIN_CHUNK_SIZE = 200
MAX_CHUNK_SIZE = 2500

# Retrieval defaults
DEFAULT_TOP_K = 4
# Cosine similarity threshold (IndexFlatIP on L2-normalized vectors is in [-1, 1]).
# Passages below this score are treated as weak/irrelevant matches.
MIN_RELEVANCE_SCORE = 0.25

# Experiment B default for Part B evaluation (changes ONLY chunk size)
EXPERIMENT_B_CHUNK_SIZE = 400

# ---------------------------------------------------------------------------
# PDF validation thresholds
# ---------------------------------------------------------------------------
# A page with fewer than this many extracted alphanumeric characters is flagged as low-text/empty
EMPTY_PAGE_CHAR_THRESHOLD = 25
# If at least this fraction of pages are empty/low-text, warn that OCR may be required
SCANNED_PDF_EMPTY_RATIO = 0.60

# ---------------------------------------------------------------------------
# Grounded QA system prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are LocalCampus AI, a strict academic document assistant. "
    "Answer the user's question ONLY using the provided document excerpts below. "
    "Do NOT use outside knowledge, do NOT guess, and do NOT invent facts, names, dates, or page numbers. "
    "When citing a fact, cite the exact page number shown in the excerpt header like [Page X]. "
    f"If the answer is not directly supported by the excerpts, respond with EXACTLY:\n{NOT_FOUND_MESSAGE}\n"
    "Keep your answer concise, accurate, and easy to read."
)

# ---------------------------------------------------------------------------
# Evaluation / Research file paths
# ---------------------------------------------------------------------------
QUESTIONS_TEMPLATE_PATH = EVAL_DIR / "questions_template.csv"
UNIVERSITY_CSV_PATH = RESEARCH_DIR / "university_scoring.csv"
UNIVERSITY_XLSX_PATH = RESEARCH_DIR / "university_scoring.xlsx"

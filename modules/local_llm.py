"""Local CPU LLM inference module supporting Qwen2.5-3B-Instruct GGUF (Q4_K_M).

Inference backends (strictly local — NO cloud APIs or external calls):
1. Primary: `llama-cpp-python` loaded once into RAM and cached.
2. Fallback: A local `llama.cpp` executable (`llama-cli`, `llama-completion`, or `main`)
   found via `LLAMA_CPP_BINARY`, `models/llama.cpp/`, or system `PATH`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import threading
import time

import config

_LLM_LOCK = threading.Lock()
_GEN_LOCK = threading.Lock()
_CACHED_LLM: dict[str, object] = {}


class LocalLLMError(RuntimeError):
    """Raised when no local LLM backend or model file is available."""


@dataclass
class LLMResponse:
    """Result from a single local LLM generation call."""

    text: str
    backend: str
    elapsed_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def find_llama_cpp_binary() -> Path | None:
    """Locate a local llama.cpp CLI binary if installed."""
    candidates: list[str] = []
    if config.LLAMA_CPP_BINARY:
        candidates.append(config.LLAMA_CPP_BINARY)

    for binary_name in ("llama-cli", "llama-completion", "main"):
        found = shutil.which(binary_name)
        if found:
            candidates.append(found)
        local_build = config.MODELS_DIR / "llama.cpp" / "build" / "bin" / binary_name
        if local_build.exists():
            candidates.append(str(local_build))
        local_root = config.MODELS_DIR / "llama.cpp" / binary_name
        if local_root.exists():
            candidates.append(str(local_root))

    for path_str in candidates:
        path = Path(path_str)
        if path.exists() and path.is_file():
            return path
    return None


def is_llama_cpp_python_available() -> bool:
    """Return True if llama_cpp can be imported."""
    try:
        import llama_cpp  # noqa: F401
        return True
    except Exception:
        return False


def get_llm_status(model_path: Path | None = None) -> dict[str, object]:
    """Return diagnostic status for the UI sidebar and tests."""
    path = Path(model_path or config.DEFAULT_MODEL_PATH)
    model_exists = path.exists() and path.stat().st_size > 100 * 1024 * 1024  # >100 MB sanity check
    has_python_pkg = is_llama_cpp_python_available()
    binary_path = find_llama_cpp_binary()

    if not model_exists:
        active_backend = "none (model file missing)"
    elif has_python_pkg:
        active_backend = "llama-cpp-python (CPU)"
    elif binary_path is not None:
        active_backend = f"llama.cpp CLI ({binary_path.name})"
    else:
        active_backend = "none (install llama-cpp-python or llama.cpp)"

    return {
        "model_path": str(path),
        "model_exists": model_exists,
        "model_size_gb": round(path.stat().st_size / (1024**3), 2) if path.exists() else 0.0,
        "llama_cpp_python": has_python_pkg,
        "llama_cpp_binary": str(binary_path) if binary_path else None,
        "ready": bool(model_exists and (has_python_pkg or binary_path is not None)),
        "active_backend": active_backend,
    }


def _load_llama_cpp_model(model_path: Path):
    """Load and cache the GGUF model in RAM using llama-cpp-python."""
    cache_key = str(model_path.resolve())
    with _LLM_LOCK:
        if cache_key not in _CACHED_LLM:
            from llama_cpp import Llama

            _CACHED_LLM[cache_key] = Llama(
                model_path=cache_key,
                n_ctx=config.LLM_CONTEXT_WINDOW,
                n_threads=config.LLM_N_THREADS,
                n_batch=config.LLM_N_BATCH,
                n_gpu_layers=0,  # Strictly CPU-only for laptop compatibility
                verbose=False,
            )
        return _CACHED_LLM[cache_key]


def format_qwen_chat_prompt(system_prompt: str, user_prompt: str) -> str:
    """Format messages using Qwen2.5 ChatML template (used for CLI fallback)."""
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _generate_with_python(
    model_path: Path,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
) -> LLMResponse:
    """Run CPU inference via llama-cpp-python."""
    llm = _load_llama_cpp_model(model_path)
    start = time.perf_counter()
    # Serialize calls into the underlying llama.cpp C++ context to prevent SIGSEGV on concurrent Streamlit reruns
    with _GEN_LOCK:
        output = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=config.LLM_TOP_P,
            repeat_penalty=config.LLM_REPEAT_PENALTY,
        )
    elapsed = time.perf_counter() - start
    text = output["choices"][0]["message"]["content"].strip()
    usage = output.get("usage", {})
    return LLMResponse(
        text=text,
        backend="llama-cpp-python (CPU)",
        elapsed_seconds=elapsed,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
    )


def _generate_with_cli(
    binary_path: Path,
    model_path: Path,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
) -> LLMResponse:
    """Fallback CPU inference using a local llama.cpp executable."""
    prompt = format_qwen_chat_prompt(system_prompt, user_prompt)
    cmd = [
        str(binary_path),
        "-m", str(model_path),
        "-p", prompt,
        "-n", str(max_tokens),
        "-c", str(config.LLM_CONTEXT_WINDOW),
        "-t", str(config.LLM_N_THREADS),
        "--temp", str(temperature),
        "--top-p", str(config.LLM_TOP_P),
        "--repeat-penalty", str(config.LLM_REPEAT_PENALTY),
        "--no-display-prompt",
    ]

    # Newer llama-cli versions support single-turn mode
    if binary_path.name == "llama-cli":
        cmd.append("--simple-io")

    start = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise LocalLLMError("Local llama.cpp inference timed out after 180 seconds.") from exc
    elapsed = time.perf_counter() - start

    if proc.returncode != 0:
        raise LocalLLMError(
            f"llama.cpp CLI exited with code {proc.returncode}: {proc.stderr.strip()[:400]}"
        )

    raw_output = proc.stdout.strip()
    # Strip trailing ChatML stop token if echoed
    raw_output = raw_output.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    if raw_output.startswith("[end of text]"):
        raw_output = raw_output.replace("[end of text]", "").strip()
    if "[end of text]" in raw_output:
        raw_output = raw_output.split("[end of text]")[0].strip()

    return LLMResponse(
        text=raw_output,
        backend=f"llama.cpp CLI ({binary_path.name})",
        elapsed_seconds=elapsed,
    )


class LocalLLM:
    """High-level interface to the local Qwen2.5-3B-Instruct GGUF model."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = Path(model_path or config.DEFAULT_MODEL_PATH)

    def status(self) -> dict[str, object]:
        return get_llm_status(self.model_path)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = config.LLM_MAX_TOKENS,
        temperature: float = config.LLM_TEMPERATURE,
    ) -> LLMResponse:
        """Generate a response strictly on local CPU hardware."""
        if not self.model_path.exists():
            raise LocalLLMError(
                f"Local GGUF model not found at:\n{self.model_path}\n\n"
                "Please download Qwen2.5-3B-Instruct (Q4_K_M) by running:\n"
                "  bash scripts/download_model.sh\n\n"
                "LocalCampus AI never switches silently to cloud APIs."
            )

        if is_llama_cpp_python_available():
            return _generate_with_python(
                self.model_path, system_prompt, user_prompt, max_tokens, temperature
            )

        binary = find_llama_cpp_binary()
        if binary is not None:
            return _generate_with_cli(
                binary, self.model_path, system_prompt, user_prompt, max_tokens, temperature
            )

        raise LocalLLMError(
            "No local inference backend is installed.\n"
            "Install `llama-cpp-python` OR place a compiled `llama.cpp` binary "
            "(`llama-cli` / `llama-completion` / `main`) in your PATH or `models/llama.cpp/`.\n"
            "See README.md for step-by-step CPU installation instructions."
        )

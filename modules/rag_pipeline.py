"""End-to-end Retrieval-Augmented Generation (RAG) pipeline.

Flow:
1. Extract & clean PDF page-by-page (preserving exact page numbers).
2. Split text into overlapping chunks with page provenance.
3. Compute & cache CPU embeddings (`all-MiniLM-L6-v2`).
4. Build & cache FAISS CPU cosine-similarity index.
5. On question: retrieve top-k passages -> check relevance threshold ->
   build strictly grounded prompt -> run local Qwen2.5-3B-Instruct ->
   return answer + source citation cards + timing metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Callable

import config
from modules.pdf_processor import ProcessedDocument, extract_pdf
from modules.text_chunker import TextChunk, chunk_document
from modules.embeddings import (
    cache_embeddings,
    embed_query,
    embed_texts,
    load_cached_embeddings,
)
from modules.vector_store import FAISSVectorStore, RetrievalResult
from modules.local_llm import LocalLLM


@dataclass
class Citation:
    """A single verifiable source citation attached to an answer."""

    rank: int
    document_name: str
    page_number: int
    chunk_id: str
    score: float
    text: str


@dataclass
class RAGAnswer:
    """Structured output returned by `RAGPipeline.answer_question()`."""

    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    not_found: bool = False
    response_time_seconds: float = 0.0
    retrieval_time_seconds: float = 0.0
    generation_time_seconds: float = 0.0
    backend: str = ""
    top_score: float = 0.0


def build_grounded_prompt(
    question: str,
    results: list[RetrievalResult],
    max_context_chars: int = 9000,
) -> str:
    """Build the user prompt containing ONLY retrieved excerpts with exact page headers.

    Caps total excerpt characters so large chunk sizes or high top-k values stay
    safely within the local model's context window.
    """
    context_blocks: list[str] = []
    used_chars = 0
    for i, res in enumerate(results, start=1):
        c = res.chunk
        header = (
            f"[Excerpt {i} | Document: {c.document_name} | Page {c.page_number} | "
            f"Relevance: {res.score:.3f}]\n"
        )
        remaining = max_context_chars - used_chars - len(header)
        if remaining <= 80:
            break
        excerpt_text = c.text if len(c.text) <= remaining else c.text[:remaining].rsplit(" ", 1)[0] + "..."
        block = header + excerpt_text
        context_blocks.append(block)
        used_chars += len(block)

    joined_context = "\n\n---\n\n".join(context_blocks)
    return (
        "DOCUMENT EXCERPTS:\n"
        f"{joined_context}\n\n"
        f"QUESTION: {question.strip()}\n\n"
        "INSTRUCTIONS: Answer strictly from the excerpts above and cite [Page X] for facts. "
        f"If the excerpts do not contain the answer, reply EXACTLY with: {config.NOT_FOUND_MESSAGE}"
    )


def _index_cache_dir(
    file_hash: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
) -> Path:
    """Compute a deterministic cache folder name for the current extraction format."""
    model_slug = embedding_model.replace("/", "_").replace(" ", "_")
    return config.CACHE_DIR / f"{file_hash}_cs{chunk_size}_ov{chunk_overlap}_{model_slug}_tables-v2"


def build_or_load_index(
    document: ProcessedDocument,
    chunk_size: int = config.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
    embedding_model: str = config.EMBEDDING_MODEL_NAME,
    force_reindex: bool = False,
    embed_fn: Callable[[list[str]], object] | None = None,
) -> tuple[FAISSVectorStore, list[TextChunk], bool]:
    """Build a FAISS index (or load it from disk cache if unchanged).

    Returns:
        (vector_store, chunks, loaded_from_cache)
    """
    cache_dir = _index_cache_dir(document.file_hash, chunk_size, chunk_overlap, embedding_model)
    emb_path = cache_dir / "embeddings.npy"

    if not force_reindex and embed_fn is None:
        cached_store = FAISSVectorStore.load(cache_dir)
        if cached_store is not None:
            return cached_store, cached_store.chunks, True

    chunks = chunk_document(document, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    store = FAISSVectorStore()

    if not chunks:
        return store, [], False

    texts = [c.text for c in chunks]
    if embed_fn is not None:
        embeddings = embed_fn(texts)
    else:
        cached_emb = None if force_reindex else load_cached_embeddings(emb_path)
        if cached_emb is not None and len(cached_emb) == len(chunks):
            embeddings = cached_emb
        else:
            embeddings = embed_texts(texts, model_name=embedding_model)
            cache_embeddings(emb_path, embeddings)

    store.build(chunks, embeddings)

    # Persist cache only for default real embedding function
    if embed_fn is None:
        store.save(cache_dir)

    return store, chunks, False


class RAGPipeline:
    """High-level coordinator tying together extraction, retrieval, and local generation."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        document: ProcessedDocument | None = None,
        llm: LocalLLM | None = None,
        embedding_model: str = config.EMBEDDING_MODEL_NAME,
        min_relevance_score: float = config.MIN_RELEVANCE_SCORE,
    ) -> None:
        self.vector_store = vector_store
        self.document = document
        self.llm = llm or LocalLLM()
        self.embedding_model = embedding_model
        self.min_relevance_score = min_relevance_score

    @classmethod
    def from_pdf(
        cls,
        pdf_source,
        document_name: str | None = None,
        chunk_size: int = config.DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
        force_reindex: bool = False,
        llm: LocalLLM | None = None,
    ) -> tuple["RAGPipeline", ProcessedDocument, bool]:
        """Extract a PDF, build/load its FAISS index, and return a ready pipeline."""
        doc = extract_pdf(pdf_source, document_name=document_name)
        store, _chunks, from_cache = build_or_load_index(
            doc,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force_reindex=force_reindex,
        )
        return cls(vector_store=store, document=doc, llm=llm), doc, from_cache

    def retrieve(self, question: str, top_k: int = config.DEFAULT_TOP_K, query_embed_fn=None) -> list[RetrievalResult]:
        """Embed a user question and retrieve the top-k passages from FAISS."""
        if query_embed_fn is not None:
            q_vec = query_embed_fn(question)
        else:
            q_vec = embed_query(question, model_name=self.embedding_model)
        return self.vector_store.search(q_vec, top_k=top_k)

    def answer_question(
        self,
        question: str,
        top_k: int = config.DEFAULT_TOP_K,
        query_embed_fn=None,
    ) -> RAGAnswer:
        """Retrieve evidence passages and generate a grounded local answer."""
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("Please enter a non-empty question.")

        total_start = time.perf_counter()

        # Step 1 & 2: Retrieve relevant passages
        ret_start = time.perf_counter()
        results = self.retrieve(cleaned_q, top_k=top_k, query_embed_fn=query_embed_fn)
        retrieval_time = time.perf_counter() - ret_start

        citations = [
            Citation(
                rank=r.rank,
                document_name=r.chunk.document_name,
                page_number=r.chunk.page_number,
                chunk_id=r.chunk.chunk_id,
                score=r.score,
                text=r.chunk.text,
            )
            for r in results
        ]

        top_score = results[0].score if results else 0.0

        # Refuse safely without calling the LLM if no relevant passage exists
        if not results or top_score < self.min_relevance_score:
            return RAGAnswer(
                question=cleaned_q,
                answer=config.NOT_FOUND_MESSAGE,
                citations=citations,
                not_found=True,
                response_time_seconds=time.perf_counter() - total_start,
                retrieval_time_seconds=retrieval_time,
                generation_time_seconds=0.0,
                backend="retrieval-threshold-guard",
                top_score=top_score,
            )

        # Step 3 & 4: Construct grounded prompt and call local Qwen model
        user_prompt = build_grounded_prompt(cleaned_q, results)
        llm_resp = self.llm.generate(
            system_prompt=config.SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        answer_text = llm_resp.text.strip() or config.NOT_FOUND_MESSAGE
        is_not_found = config.NOT_FOUND_MESSAGE.lower() in answer_text.lower()

        return RAGAnswer(
            question=cleaned_q,
            answer=answer_text,
            citations=citations,
            not_found=is_not_found,
            response_time_seconds=time.perf_counter() - total_start,
            retrieval_time_seconds=retrieval_time,
            generation_time_seconds=llm_resp.elapsed_seconds,
            backend=llm_resp.backend,
            top_score=top_score,
        )

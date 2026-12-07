"""Document ingestion, overlapping chunking, and hybrid semantic retrieval."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from openai import OpenAI, OpenAIError

from src.schemas import RetrievedChunk

SUPPORTED_SUFFIXES = {".txt", ".md"}
LOGGER = logging.getLogger(__name__)
HEADING_RE = re.compile(
    r"^\s*(?:(?:#{1,6}\s+)|(?:SECTION\s+\d+\s*[-:.]\s*))(.+?)\s*$",
    re.IGNORECASE,
)


def _section_for_line(line: str, current: str) -> str:
    match = HEADING_RE.match(line)
    if match:
        return match.group(1).strip()
    if line.strip() and line.strip().isupper() and len(line.strip()) < 100:
        return line.strip().title()
    return current


def chunk_text(
    text: str,
    *,
    doc_id: str,
    chunk_size: int = 180,
    overlap: int = 35,
) -> list[dict[str, str]]:
    """Split text into word-bounded chunks, retaining section metadata."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    sections: list[tuple[str, str]] = []
    current_section = "General"
    body_lines: list[str] = []
    for line in text.splitlines():
        section = _section_for_line(line, current_section)
        if section != current_section:
            if body_lines:
                sections.append((current_section, "\n".join(body_lines).strip()))
                body_lines = []
            current_section = section
        body_lines.append(line)
    if body_lines:
        sections.append((current_section, "\n".join(body_lines).strip()))

    chunks: list[dict[str, str]] = []
    step = chunk_size - overlap
    for section, content in sections:
        words = content.split()
        if not words:
            continue
        for start in range(0, len(words), step):
            part = words[start : start + chunk_size]
            if not part:
                continue
            chunks.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": f"{doc_id}::chunk-{len(chunks) + 1:04d}",
                    "section": section,
                    "content": " ".join(part),
                }
            )
            if start + chunk_size >= len(words):
                break
    return chunks


class RequirementRetriever:
    """In-memory TF-IDF embedding index for requirement documents."""

    def __init__(
        self,
        documents_dir: str | Path = "sample_docs",
        *,
        chunk_size: int = 180,
        overlap: int = 35,
        embedding_provider: Literal["auto", "openai", "tfidf"] | None = None,
        embedding_model: str | None = None,
        embedding_client: Any | None = None,
    ) -> None:
        self.documents_dir = Path(documents_dir)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: list[dict[str, str]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: csr_matrix | None = None
        self._dense_matrix: np.ndarray | None = None
        self._embedding_client = embedding_client
        self._embedding_model = embedding_model or os.getenv(
            "DOCUFLOW_EMBEDDING_MODEL", "text-embedding-3-small"
        )
        configured_provider = embedding_provider or os.getenv(
            "DOCUFLOW_EMBEDDING_PROVIDER", "auto"
        )
        if configured_provider not in {"auto", "openai", "tfidf"}:
            raise ValueError(
                "embedding_provider must be 'auto', 'openai', or 'tfidf'"
            )
        self.embedding_provider = "tfidf"
        self._configured_provider = configured_provider
        self._ingest_documents()

    def _ingest_documents(self) -> None:
        paths = sorted(
            path
            for path in self.documents_dir.glob("**/*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        )
        for path in paths:
            doc_id = path.stem
            self.chunks.extend(
                chunk_text(
                    path.read_text(encoding="utf-8"),
                    doc_id=doc_id,
                    chunk_size=self.chunk_size,
                    overlap=self.overlap,
                )
            )
        if self.chunks:
            self._vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            self._tfidf_matrix = self._vectorizer.fit_transform(
                chunk["content"] for chunk in self.chunks
            )
            has_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
            use_openai = (
                self._configured_provider == "openai"
                or self._configured_provider == "auto" and has_key
                or self._embedding_client is not None
            )
            if not use_openai:
                return
            if self._embedding_client is None and not has_key:
                LOGGER.warning(
                    "OpenAI embeddings requested without OPENAI_API_KEY; "
                    "using local TF-IDF retrieval."
                )
                return
            try:
                if self._embedding_client is None:
                    self._embedding_client = OpenAI(
                        timeout=5.0,
                        max_retries=0,
                    )
                self._dense_matrix = self._embed_texts(
                    [chunk["content"] for chunk in self.chunks]
                )
                self.embedding_provider = "openai"
            except (OpenAIError, OSError, ValueError) as exc:
                self._fallback_to_tfidf(exc)

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        if self._embedding_client is None:
            raise ValueError("An OpenAI embedding client is not available")
        vectors: list[list[float]] = []
        batch_size = 64
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self._embedding_client.embeddings.create(
                model=self._embedding_model,
                input=batch,
            )
            batch_vectors = [
                item.embedding
                for item in sorted(response.data, key=lambda item: item.index)
            ]
            if len(batch_vectors) != len(batch):
                raise ValueError("Embedding response did not match the input batch")
            vectors.extend(batch_vectors)
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise ValueError("Embedding response contained invalid vectors")
        return matrix

    def _fallback_to_tfidf(self, error: Exception) -> None:
        self._dense_matrix = None
        self.embedding_provider = "tfidf"
        LOGGER.warning(
            "Dense embeddings unavailable (%s); using local TF-IDF retrieval.",
            error,
        )

    def search(self, query: str, *, top_k: int = 4) -> list[RetrievedChunk]:
        """Return the most similar chunks, omitting zero-evidence matches."""
        if top_k < 1:
            raise ValueError("top_k must be greater than zero")
        if (
            not query.strip()
            or self._vectorizer is None
            or self._tfidf_matrix is None
        ):
            return []
        if self.embedding_provider == "openai" and self._dense_matrix is not None:
            try:
                query_vector = self._embed_texts([query])
                if query_vector.shape[1] != self._dense_matrix.shape[1]:
                    raise ValueError(
                        "Query embedding dimension did not match the index"
                    )
            except (OpenAIError, OSError, ValueError) as exc:
                self._fallback_to_tfidf(exc)
            else:
                scores = cosine_similarity(query_vector, self._dense_matrix).ravel()
        if self.embedding_provider == "tfidf":
            query_vector = self._vectorizer.transform([query])
            scores = cosine_similarity(query_vector, self._tfidf_matrix).ravel()
        ranked_indices = sorted(
            range(len(scores)), key=lambda index: float(scores[index]), reverse=True
        )
        results: list[RetrievedChunk] = []
        for index in ranked_indices:
            score = min(1.0, max(0.0, float(scores[index])))
            if score <= 0:
                break
            chunk = self.chunks[index]
            results.append(RetrievedChunk(**chunk, score=score))
            if len(results) >= top_k:
                break
        return results


def load_chunks(documents_dir: str | Path = "sample_docs") -> Iterable[dict[str, str]]:
    """Yield the indexed chunks for callers that need raw chunk metadata."""
    retriever = RequirementRetriever(documents_dir)
    yield from retriever.chunks

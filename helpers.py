"""Helper functions for PDF extraction, chunking, vector search, and LLM QA."""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)
from pypdf import PdfReader
from pypdf.errors import PdfReadError

DEFAULT_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_TOP_K = 4

SYSTEM_PROMPT = (
    "You are a helpful document assistant. Answer the user's question using ONLY "
    "the provided PDF excerpts. Cite the source page numbers inline like [Page 3] "
    "whenever you state information from the excerpts. If the excerpts do not contain "
    "enough information to answer the question, state clearly that you could not find "
    "the answer in the uploaded PDF rather than guessing."
)


class PDFChatError(Exception):
    """Base exception for expected application errors in pdf-chat."""


class ConfigurationError(PDFChatError):
    """Raised when required environment configuration is missing or invalid."""


class PDFExtractionError(PDFChatError):
    """Raised when a PDF is empty, corrupted, encrypted, or has no extractable text."""


class LLMServiceError(PDFChatError):
    """Raised when embedding or chat completion calls fail."""


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration loaded from environment variables."""

    api_key: str
    base_url: str | None = None
    chat_model: str = DEFAULT_CHAT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL


@dataclass(frozen=True)
class PageText:
    """Extracted text content for a single 1-indexed PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    """A slice of extracted PDF text retaining its source page attribution."""

    chunk_id: int
    page_number: int
    text: str


def load_config() -> AppConfig:
    """Load configuration from `.env` and validate that an API key is present."""
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_openai_api_key_here":
        raise ConfigurationError(
            "OPENAI_API_KEY is missing. Copy `.env.example` to `.env` and set your API key."
        )

    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    chat_model = os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL).strip() or DEFAULT_CHAT_MODEL
    embedding_model = (
        os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL
    )

    return AppConfig(
        api_key=api_key,
        base_url=base_url,
        chat_model=chat_model,
        embedding_model=embedding_model,
    )


def create_openai_client(config: AppConfig) -> OpenAI:
    """Create an OpenAI client using the validated application config."""
    return OpenAI(api_key=config.api_key, base_url=config.base_url)


def _normalize_whitespace(text: str) -> str:
    """Collapse erratic PDF spacing while keeping paragraph breaks intact."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pdf_pages(pdf_bytes: bytes) -> list[PageText]:
    """Extract non-empty text pages from raw PDF bytes with 1-indexed page numbers."""
    if not pdf_bytes:
        raise PDFExtractionError("The uploaded file is empty.")

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except (PdfReadError, Exception) as exc:
        raise PDFExtractionError(
            "Could not read the uploaded file. Please ensure it is a valid PDF."
        ) from exc

    if reader.is_encrypted:
        # Attempt empty-password decryption for owner-locked PDFs without user passwords.
        try:
            decrypt_result = reader.decrypt("")
        except Exception as exc:
            raise PDFExtractionError(
                "This PDF is password-protected and cannot be read."
            ) from exc
        if decrypt_result == 0:
            raise PDFExtractionError(
                "This PDF is password-protected. Please upload an unlocked PDF."
            )

    if len(reader.pages) == 0:
        raise PDFExtractionError("The uploaded PDF contains zero pages.")

    pages: list[PageText] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            raw_text = ""

        normalized = _normalize_whitespace(raw_text)
        if normalized:
            pages.append(PageText(page_number=page_num, text=normalized))

    if not pages:
        raise PDFExtractionError(
            "No extractable text was found in this PDF. It appears to be a scanned or "
            "image-only document, which requires OCR before text search can work."
        )

    return pages


def _find_split_end(text: str, start: int, target_end: int) -> int:
    """Prefer breaking on a newline or space near target_end to avoid mid-word splits."""
    if target_end >= len(text):
        return len(text)

    search_window_start = start + (target_end - start) // 2
    for separator in ("\n\n", "\n", ". ", " "):
        idx = text.rfind(separator, search_window_start, target_end)
        if idx != -1:
            return idx + len(separator)

    return target_end


def chunk_pages(
    pages: Sequence[PageText],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Split extracted PDF pages into overlapping chunks while preserving page numbers."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    chunks: list[TextChunk] = []
    chunk_id = 0

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        start = 0
        text_len = len(text)
        while start < text_len:
            target_end = min(start + chunk_size, text_len)
            end = _find_split_end(text, start, target_end)
            piece = text[start:end].strip()

            if piece:
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        page_number=page.page_number,
                        text=piece,
                    )
                )
                chunk_id += 1

            if end >= text_len:
                break

            # Guarantee forward progress even if a clean separator matched very early.
            next_start = max(end - chunk_overlap, start + 1)
            start = next_start

    return chunks


class InMemoryVectorStore:
    """Simple numpy-backed in-memory vector store using cosine similarity."""

    def __init__(self) -> None:
        self._chunks: list[TextChunk] = []
        self._embeddings: np.ndarray | None = None

    @property
    def size(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._chunks)

    @staticmethod
    def _l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
        """Normalize rows to unit L2 norm while leaving zero vectors as zeros."""
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        return matrix / safe_norms

    def add(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Store chunks alongside their L2-normalized embedding vectors."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")
        if not chunks:
            raise ValueError("Cannot add empty chunks to the vector store.")

        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("Embeddings must be a 2D array aligned with chunks.")

        normalized = self._l2_normalize_matrix(matrix)
        self._chunks.extend(chunks)
        if self._embeddings is None:
            self._embeddings = normalized
        else:
            self._embeddings = np.vstack([self._embeddings, normalized])

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = DEFAULT_TOP_K,
    ) -> list[tuple[TextChunk, float]]:
        """Return the top-k chunks ranked by cosine similarity descending."""
        if self._embeddings is None or not self._chunks or top_k <= 0:
            return []

        query_vec = np.asarray(query_embedding, dtype=np.float32)
        if query_vec.ndim != 1 or query_vec.shape[0] != self._embeddings.shape[1]:
            raise ValueError("Query embedding dimension does not match indexed vectors.")

        query_norm = float(np.linalg.norm(query_vec))
        if query_norm == 0.0:
            return []

        normalized_query = query_vec / query_norm
        # Because rows and query are unit vectors, dot product equals cosine similarity.
        similarities = self._embeddings @ normalized_query
        limit = min(top_k, len(self._chunks))
        top_indices = np.argsort(similarities)[::-1][:limit]

        return [
            (self._chunks[int(idx)], float(similarities[int(idx)]))
            for idx in top_indices
        ]


def _translate_openai_error(exc: Exception, operation: str) -> LLMServiceError:
    """Convert low-level OpenAI SDK exceptions into clear, user-friendly messages."""
    if isinstance(exc, AuthenticationError):
        return LLMServiceError(
            "Authentication failed. Please check that OPENAI_API_KEY in `.env` is valid."
        )
    if isinstance(exc, RateLimitError):
        return LLMServiceError(
            f"Rate limit or quota reached while {operation}. Please try again shortly."
        )
    if isinstance(exc, APIConnectionError):
        return LLMServiceError(
            f"Could not connect to the LLM API while {operation}. Check your internet connection."
        )
    if isinstance(exc, APIError):
        return LLMServiceError(f"LLM API error while {operation}: {exc}")
    return LLMServiceError(f"Unexpected error while {operation}: {exc}")


def embed_texts(
    client: OpenAI,
    texts: Sequence[str],
    model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 64,
) -> list[list[float]]:
    """Generate embeddings for a list of strings in bounded batches."""
    if not texts:
        return []

    vectors: list[list[float]] = []
    text_list = list(texts)

    for start in range(0, len(text_list), batch_size):
        batch = text_list[start : start + batch_size]
        try:
            response = client.embeddings.create(model=model, input=batch)
        except Exception as exc:
            raise _translate_openai_error(exc, "creating embeddings") from exc

        # Sort by index in case a provider returns batch items out of order.
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors.extend(item.embedding for item in ordered)

    return vectors


def build_vector_store(
    client: OpenAI,
    chunks: Sequence[TextChunk],
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> InMemoryVectorStore:
    """Embed extracted chunks and populate a fresh in-memory vector store."""
    store = InMemoryVectorStore()
    embeddings = embed_texts(
        client=client,
        texts=[chunk.text for chunk in chunks],
        model=embedding_model,
    )
    store.add(chunks, embeddings)
    return store


def format_context_for_prompt(retrieved: Sequence[tuple[TextChunk, float]]) -> str:
    """Format retrieved chunks with explicit page labels for LLM grounding."""
    blocks = [
        f"[Page {chunk.page_number}]\n{chunk.text}"
        for chunk, _score in retrieved
    ]
    return "\n\n---\n\n".join(blocks)


def answer_question(
    client: OpenAI,
    vector_store: InMemoryVectorStore,
    question: str,
    config: AppConfig,
    chat_history: Sequence[dict[str, str]] | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[str, list[int], list[tuple[TextChunk, float]]]:
    """Retrieve relevant chunks and generate a page-cited answer for a question."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    query_embedding = embed_texts(
        client=client,
        texts=[cleaned_question],
        model=config.embedding_model,
    )[0]

    retrieved = vector_store.search(query_embedding=query_embedding, top_k=top_k)
    if not retrieved:
        return (
            "I could not find relevant text in the uploaded PDF to answer that question.",
            [],
            [],
        )

    source_pages = sorted({chunk.page_number for chunk, _score in retrieved})
    context_text = format_context_for_prompt(retrieved)

    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Include only the most recent 6 turns to support follow-ups without bloating context.
    if chat_history:
        for msg in list(chat_history)[-6:]:
            role = msg.get("role")
            content = msg.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

    user_prompt = (
        f"PDF Excerpts:\n{context_text}\n\n"
        f"Question: {cleaned_question}\n\n"
        "Answer clearly and cite the [Page N] numbers from the excerpts above."
    )
    messages.append({"role": "user", "content": user_prompt})

    try:
        response = client.chat.completions.create(
            model=config.chat_model,
            messages=messages,
            temperature=0.2,
        )
    except Exception as exc:
        raise _translate_openai_error(exc, "generating an answer") from exc

    answer_text = (response.choices[0].message.content or "").strip()
    if not answer_text:
        answer_text = "The model returned an empty response. Please try rephrasing your question."

    return answer_text, source_pages, retrieved

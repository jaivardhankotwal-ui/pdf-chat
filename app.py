"""Streamlit UI for chatting with an uploaded PDF using in-memory RAG."""

from __future__ import annotations

import hashlib

import streamlit as st

from helpers import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    ConfigurationError,
    LLMServiceError,
    PDFExtractionError,
    answer_question,
    build_vector_store,
    chunk_pages,
    create_openai_client,
    extract_pdf_pages,
    load_config,
)


def _init_session_state() -> None:
    """Initialize required keys in Streamlit session state."""
    defaults = {
        "pdf_hash": None,
        "pdf_name": None,
        "page_count": 0,
        "chunk_count": 0,
        "vector_store": None,
        "messages": [],
        "index_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_document_state() -> None:
    """Clear the indexed PDF and chat history when switching documents."""
    st.session_state.pdf_hash = None
    st.session_state.pdf_name = None
    st.session_state.page_count = 0
    st.session_state.chunk_count = 0
    st.session_state.vector_store = None
    st.session_state.messages = []
    st.session_state.index_error = None


def _render_sources(source_pages: list[int], excerpts: list[dict]) -> None:
    """Display cited page numbers and expandable retrieved chunks under an answer."""
    if not source_pages:
        return

    page_labels = ", ".join(f"Page {page}" for page in source_pages)
    st.caption(f"Sources: {page_labels}")

    if excerpts:
        with st.expander("View retrieved PDF excerpts"):
            for item in excerpts:
                st.markdown(
                    f"**Page {item['page_number']}** (similarity: `{item['score']:.3f}`)"
                )
                st.text(item["text"])


def main() -> None:
    """Render the PDF Chat Streamlit application."""
    st.set_page_config(page_title="PDF Chat", page_icon="📄", layout="centered")
    _init_session_state()

    st.title("📄 PDF Chat")
    st.write("Upload a PDF and ask questions grounded in its pages with source citations.")

    # Load and validate environment configuration upfront so missing keys fail cleanly.
    config = None
    config_error = None
    try:
        config = load_config()
    except ConfigurationError as exc:
        config_error = str(exc)

    with st.sidebar:
        st.header("Settings")
        if config_error:
            st.error(config_error)
        else:
            st.success(f"API key loaded (`{config.chat_model}`)")

        top_k = st.slider(
            "Top-K chunks to retrieve",
            min_value=1,
            max_value=10,
            value=DEFAULT_TOP_K,
            help="Higher values include more context per question.",
        )
        st.caption(
            f"Chunking: {DEFAULT_CHUNK_SIZE} chars with {DEFAULT_CHUNK_OVERLAP} overlap"
        )

        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
        help="Text-based PDFs work best. Scanned image-only PDFs require OCR.",
    )

    if uploaded_file is None:
        if st.session_state.pdf_hash is not None:
            _reset_document_state()
        st.info("Upload a PDF above to start asking questions.")
        return

    pdf_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Re-index only when a new PDF is uploaded so chat reruns stay fast.
    if file_hash != st.session_state.pdf_hash:
        _reset_document_state()
        st.session_state.pdf_hash = file_hash
        st.session_state.pdf_name = uploaded_file.name

        if config is None:
            st.session_state.index_error = config_error
        else:
            with st.spinner(f"Reading and indexing `{uploaded_file.name}`..."):
                try:
                    pages = extract_pdf_pages(pdf_bytes)
                    chunks = chunk_pages(
                        pages,
                        chunk_size=DEFAULT_CHUNK_SIZE,
                        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                    )
                    client = create_openai_client(config)
                    store = build_vector_store(
                        client=client,
                        chunks=chunks,
                        embedding_model=config.embedding_model,
                    )
                    st.session_state.page_count = len(pages)
                    st.session_state.chunk_count = len(chunks)
                    st.session_state.vector_store = store
                except (PDFExtractionError, LLMServiceError, ValueError) as exc:
                    st.session_state.index_error = str(exc)

    if st.session_state.index_error:
        st.error(st.session_state.index_error)
        return

    if st.session_state.vector_store is None:
        return

    st.success(
        f"Indexed **{st.session_state.pdf_name}** — "
        f"{st.session_state.page_count} page(s) with text, "
        f"{st.session_state.chunk_count} chunk(s) ready."
    )

    # Render persisted chat history.
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources(msg.get("source_pages", []), msg.get("excerpts", []))

    question = st.chat_input("Ask a question about this PDF...")
    if not question:
        return

    if config is None:
        st.error(config_error or "Missing API key configuration.")
        return

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching document and drafting answer..."):
            try:
                client = create_openai_client(config)
                answer, source_pages, retrieved = answer_question(
                    client=client,
                    vector_store=st.session_state.vector_store,
                    question=question,
                    config=config,
                    chat_history=st.session_state.messages,
                    top_k=top_k,
                )
            except (LLMServiceError, ValueError) as exc:
                st.error(str(exc))
                return

        excerpts = [
            {
                "page_number": chunk.page_number,
                "score": score,
                "text": chunk.text,
            }
            for chunk, score in retrieved
        ]
        st.markdown(answer)
        _render_sources(source_pages, excerpts)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "source_pages": source_pages,
            "excerpts": excerpts,
        }
    )


if __name__ == "__main__":
    main()

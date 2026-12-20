# PDF Chat

Ask questions about any text-based PDF and get grounded answers with source page numbers—powered by in-memory vector search and an LLM.

## Demo / Screenshot

> **Placeholder:** Add a screenshot or GIF of the running Streamlit app here (for example: `![PDF Chat Demo](docs/demo.gif)`).

## Features

- **Page-accurate PDF extraction** using `pypdf` with graceful handling for empty, corrupted, password-protected, and scanned (image-only) PDFs.
- **Overlapping text chunking** that preserves context across boundaries and retains exact 1-indexed source page numbers.
- **Zero-database in-memory vector store** built with NumPy cosine similarity (`InMemoryVectorStore`).
- **Cited answers & excerpt inspection** showing exact source page numbers and similarity scores under every response.
- **Persistent UI chat history** per uploaded document, plus configurable Top-K retrieval in the sidebar.
- **Environment-based API keys** loaded cleanly from `.env` (never hardcoded).

## Setup

1. **Clone the repository and enter the project directory:**

   ```bash
   git clone https://github.com/jaivardhankotwal-ui/pdf-chat.git
   cd pdf-chat
   ```

2. **Create and activate a virtual environment:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your API key:**

   ```bash
   cp .env.example .env
   ```

   Open `.env` and set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`, `OPENAI_CHAT_MODEL`, or `OPENAI_EMBEDDING_MODEL`).

## Usage

Start the Streamlit app:

```bash
streamlit run app.py
```

1. Upload a PDF file using the file uploader.
2. Wait briefly while the app extracts pages, chunks the text, and builds the in-memory vector index.
3. Ask questions in the chat box at the bottom of the page.
4. Expand **View retrieved PDF excerpts** below any answer to inspect the exact source passages and similarity scores.

## How It Works

```text
PDF Upload ──▶ pypdf Page Extraction ──▶ Overlapping Chunks (with page #)
                                                   │
                                                   ▼
User Question ──▶ Query Embedding ──▶ NumPy Cosine Similarity (Top-K)
                                                   │
                                                   ▼
                        Retrieved Chunks + Question + History ──▶ LLM ──▶ Answer + [Page N] Citations
```

1. **Extract & Chunk:** `extract_pdf_pages` reads each page via `pypdf`, skips blank pages while keeping real page numbers, and raises clear errors if the file is empty or scanned with no text layer. `chunk_pages` splits each page into overlapping 1,000-character chunks (200-character overlap), snapping to whitespace or sentence boundaries where possible.
2. **Embed & Index:** Each chunk is embedded via the OpenAI Embeddings API in batches and L2-normalized inside `InMemoryVectorStore` (backed by a NumPy matrix in session memory—no external database).
3. **Retrieve & Answer:** When you ask a question, the query is embedded and matched against all stored chunk vectors via matrix dot product (cosine similarity). The top-k chunks are passed to the chat model with strict instructions to cite `[Page N]` and avoid guessing beyond the excerpts.

## Running Tests

```bash
python3 -m unittest discover -s tests
```

## License

This project is licensed under the [MIT License](LICENSE).

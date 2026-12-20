"""Unit tests for pdf-chat helper functions."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from helpers import (
    ConfigurationError,
    InMemoryVectorStore,
    PDFExtractionError,
    PageText,
    TextChunk,
    answer_question,
    chunk_pages,
    extract_pdf_pages,
    load_config,
)


def _make_minimal_pdf(page_texts: list[str]) -> bytes:
    """Build a tiny valid PDF byte payload containing the given page strings."""
    objects: list[bytes] = []

    # Object 1: Catalog, Object 2: Pages
    page_ids = []
    next_id = 4  # Object 3 is the Helvetica font resource.
    for _ in page_texts:
        page_ids.append(next_id)
        next_id += 2  # Each page uses 1 Page object + 1 Contents stream object.

    kids_ref = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_ref}] /Count {len(page_ids)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for idx, text in enumerate(page_texts):
        page_obj_id = 4 + idx * 2
        stream_obj_id = page_obj_id + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_body = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        objects.append(
            (
                f"{page_obj_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> "
                f"/Contents {stream_obj_id} 0 R >>\nendobj\n"
            ).encode("ascii")
        )
        objects.append(
            f"{stream_obj_id} 0 obj\n<< /Length {len(stream_body)} >>\nstream\n".encode(
                "ascii"
            )
            + stream_body
            + b"\nendstream\nendobj\n"
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


class TestPDFExtractionAndChunking(unittest.TestCase):
    def test_extract_pdf_pages_preserves_page_numbers(self) -> None:
        pdf_bytes = _make_minimal_pdf(["First page content", "", "Third page content"])
        pages = extract_pdf_pages(pdf_bytes)
        self.assertEqual([p.page_number for p in pages], [1, 3])
        self.assertIn("First page content", pages[0].text)
        self.assertIn("Third page content", pages[1].text)

    def test_empty_bytes_raises_pdf_extraction_error(self) -> None:
        with self.assertRaises(PDFExtractionError):
            extract_pdf_pages(b"")

    def test_corrupted_bytes_raises_pdf_extraction_error(self) -> None:
        with self.assertRaises(PDFExtractionError):
            extract_pdf_pages(b"not a real pdf")

    def test_scanned_pdf_without_text_raises_clear_error(self) -> None:
        pdf_bytes = _make_minimal_pdf(["   ", ""])
        with self.assertRaises(PDFExtractionError) as ctx:
            extract_pdf_pages(pdf_bytes)
        self.assertIn("scanned", str(ctx.exception).lower())

    def test_chunk_pages_creates_overlapping_chunks_with_page_numbers(self) -> None:
        long_text = " ".join(f"word{i}" for i in range(120))
        pages = [PageText(page_number=2, text=long_text)]
        chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=50)

        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(chunk.page_number == 2 for chunk in chunks))
        # Adjacent chunks should share overlapping words.
        tail_words = set(chunks[0].text.split()[-5:])
        head_words = set(chunks[1].text.split()[:10])
        self.assertTrue(tail_words.intersection(head_words))

    def test_chunk_pages_validates_overlap_bounds(self) -> None:
        with self.assertRaises(ValueError):
            chunk_pages([PageText(1, "hello")], chunk_size=100, chunk_overlap=100)


class TestVectorStoreAndConfig(unittest.TestCase):
    def test_cosine_similarity_ranking(self) -> None:
        store = InMemoryVectorStore()
        chunks = [
            TextChunk(0, 1, "Cats sleep in the sun."),
            TextChunk(1, 3, "Quarterly revenue grew by 25 percent."),
            TextChunk(2, 4, "Python uses indentation for blocks."),
        ]
        embeddings = [
            [1.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],  # Unnormalized input should still normalize cleanly.
            [0.0, 0.0, 1.0],
        ]
        store.add(chunks, embeddings)

        results = store.search([0.1, 0.9, 0.0], top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][0].page_number, 3)
        self.assertGreater(results[0][1], results[1][1])

    def test_zero_query_vector_returns_empty_safely(self) -> None:
        store = InMemoryVectorStore()
        store.add([TextChunk(0, 1, "Sample")], [[1.0, 0.0]])
        self.assertEqual(store.search([0.0, 0.0], top_k=1), [])

    def test_missing_api_key_raises_configuration_error(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            with patch("helpers.load_dotenv"):
                with self.assertRaises(ConfigurationError):
                    load_config()

    def test_answer_question_returns_answer_and_source_pages(self) -> None:
        store = InMemoryVectorStore()
        store.add(
            [
                TextChunk(0, 2, "The project deadline is October 15."),
                TextChunk(1, 5, "Lunch is served at noon."),
            ],
            [[1.0, 0.0], [0.0, 1.0]],
        )

        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(index=0, embedding=[0.98, 0.02])]
        )
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="The deadline is October 15 [Page 2].")
                )
            ]
        )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=False):
            with patch("helpers.load_dotenv"):
                cfg = load_config()

        answer, pages, retrieved = answer_question(
            client=mock_client,
            vector_store=store,
            question="When is the deadline?",
            config=cfg,
            top_k=1,
        )
        self.assertIn("October 15", answer)
        self.assertEqual(pages, [2])
        self.assertEqual(len(retrieved), 1)


if __name__ == "__main__":
    unittest.main()

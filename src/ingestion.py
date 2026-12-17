"""
Document Ingestion Module (ingestion.py)

Extracts text page-by-page from an HR policy PDF using PyMuPDF (fitz),
preserves page numbers and detected section headings, and splits the text
into overlapping chunks suitable for semantic retrieval.
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from typing import List

import pymupdf  # PyMuPDF

try:
    import pytesseract
    from PIL import Image
except ImportError:  # Optional OCR fallback
    pytesseract = None
    Image = None


@dataclass
class DocumentChunk:
    """Represents a single chunk of text extracted from the policy PDF."""

    chunk_id: str
    document_name: str
    page_number: int
    section_name: str
    text: str


def _ocr_page(page: pymupdf.Page) -> str:
    """Fallback OCR extraction for scanned PDF pages using PyMuPDF + pytesseract."""
    if pytesseract is None or Image is None:
        return ""
    default_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(default_tesseract):
        pytesseract.pytesseract.tesseract_cmd = default_tesseract
    pixmap = page.get_pixmap(dpi=200)
    image = Image.open(io.BytesIO(pixmap.tobytes("png")))
    return pytesseract.image_to_string(image) or ""


def _detect_section_name(page_text: str, previous_section: str) -> str:
    """
    Attempt to identify a section heading from the lines of a page.
    Looks for numbered headings (e.g., '1. Purpose', '3.2 Sick Leave') or
    short Title/UPPERCASE heading lines. Falls back to the previous section.
    """
    for raw_line in page_text.splitlines():
        line = raw_line.strip()
        if not line or len(line) < 4 or len(line) > 80:
            continue

        # Match numbered headings like "1. Objective" or "2.1 Leave Types"
        if re.match(r"^\d+(\.\d+)*\.?\s+[A-Za-z].+", line):
            return line

        # Match short all-caps headings like "ELIGIBILITY" or "SICK LEAVE"
        if line.isupper() and any(ch.isalpha() for ch in line):
            return line.title()

    return previous_section


def _split_text_with_overlap(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> List[str]:
    """
    Split text into chunks of approximately `chunk_size` characters with
    `overlap` characters of overlap, avoiding cutting words in half.
    """
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_length = len(cleaned)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Try not to cut in the middle of a word when not at the end of text
        if end < text_length:
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start + chunk_size // 2:
                end = last_space

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        # Move start back by `overlap` characters, aligned to a word boundary
        next_start = max(end - overlap, start + 1)
        if next_start < text_length:
            space_after = cleaned.find(" ", next_start)
            if space_after != -1 and space_after < end:
                next_start = space_after + 1
        start = next_start

    return chunks


def load_and_chunk_pdf(
    pdf_path: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> tuple[List[DocumentChunk], dict]:
    """
    Open a PDF file, extract text page-by-page, and divide it into chunks
    with metadata (chunk_id, document_name, page_number, section_name, text).

    Returns:
        A tuple of (list of DocumentChunk, ingestion_summary dict).
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"Policy PDF not found at '{pdf_path}'. "
            "Please place your HR leave policy PDF in the 'data/' folder."
        )

    if overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk_size.")

    document_name = os.path.basename(pdf_path)
    chunks: List[DocumentChunk] = []
    empty_pages: List[int] = []
    current_section = "General"
    chunk_counter = 1

    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to open PDF '{pdf_path}': {exc}") from exc

    total_pages = len(doc)
    if total_pages == 0:
        doc.close()
        raise ValueError(f"The PDF '{document_name}' contains 0 pages.")

    try:
        for page_index in range(total_pages):
            page_number = page_index + 1  # 1-indexed for human-readable citations
            page = doc[page_index]
            page_text = page.get_text("text") or ""

            if not page_text.strip():
                try:
                    page_text = _ocr_page(page)
                except Exception as exc:
                    raise RuntimeError(
                        f"Page {page_number} of '{document_name}' appears to be scanned, "
                        f"and OCR failed ({exc}). Install Tesseract OCR or use a text-based PDF."
                    ) from exc

            if not page_text.strip():
                empty_pages.append(page_number)
                continue

            current_section = _detect_section_name(page_text, current_section)
            page_chunks = _split_text_with_overlap(
                page_text,
                chunk_size=chunk_size,
                overlap=overlap,
            )

            for chunk_text in page_chunks:
                # Refine section name per chunk if a heading appears inside the chunk
                chunk_section = _detect_section_name(chunk_text, current_section)
                chunk_id = f"{document_name}_p{page_number}_c{chunk_counter}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_name=document_name,
                        page_number=page_number,
                        section_name=chunk_section,
                        text=chunk_text,
                    )
                )
                chunk_counter += 1
    finally:
        doc.close()

    if not chunks:
        raise ValueError(
            f"No readable text could be extracted from '{document_name}'. "
            "Ensure the PDF is not a scanned image without OCR text."
        )

    summary = {
        "document_name": document_name,
        "total_pages": total_pages,
        "empty_pages": empty_pages,
        "total_chunks": len(chunks),
    }
    return chunks, summary

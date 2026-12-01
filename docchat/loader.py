"""PDF loading and chunking."""

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


@dataclass(frozen=True)
class Chunk:
    id: int
    page: int  # 1-based, matching what a PDF viewer shows
    text: str


def read_pages(source: str | Path | bytes) -> list[str]:
    """Return the text of each page. Accepts a path or the raw bytes of a PDF."""
    stream = BytesIO(source) if isinstance(source, bytes) else source
    reader = PdfReader(stream)
    return [page.extract_text() or "" for page in reader.pages]


def chunk_pages(
    pages: list[str], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    """Split each page separately, so every chunk has exactly one page number."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks: list[Chunk] = []
    for number, text in enumerate(pages, start=1):
        for piece in splitter.split_text(text):
            chunks.append(Chunk(id=len(chunks), page=number, text=piece))
    return chunks


def readable(text: str) -> str:
    """Undo the PDF's hard line wrapping, for display only.

    A hyphen at the end of a line is always kept. It may be part of an identifier or a
    compound word, and readers use this text to check answers.
    """
    return " ".join(re.sub(r"(?<=\w)-[ \t]*\n\s*(?=\w)", "-", text).split())


def load_pdf(source: str | Path | bytes) -> list[Chunk]:
    chunks = chunk_pages(read_pages(source))
    if not chunks:
        raise ValueError(
            "No text found in this PDF. Scanned or image-only PDFs need OCR first."
        )
    return chunks

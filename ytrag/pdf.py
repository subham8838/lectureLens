"""PDF notes -> Chunk[].

Same Chunk type as the video pipeline, just a different source.
A PDF has no timestamps, so chunking happens in the text domain:
~1000 characters per chunk with 150 characters of overlap, never
splitting in the middle of a word if it can be avoided.

chunk_id is deterministic — f"pdf:{file_name}:{page_no}:{chunk_no}" —
so re-ingesting the same PDF is an upsert (overwrite), not a duplicate,
exactly like the video pipeline's "videoid:start_sec" ids.
"""

from pathlib import Path

from pypdf import PdfReader

from ytrag.config import PDF_CHUNK_CHARS, PDF_CHUNK_OVERLAP
from ytrag.models import Chunk

MIN_PAGE_CHARS = 50


def chunk_pdf(path: str | Path, subject: str = "") -> list[Chunk]:
    """Extract text from a PDF and split it into retrievable chunks."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    reader = PdfReader(str(pdf_path))
    chunks: list[Chunk] = []

    for page_no, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if len(text) < MIN_PAGE_CHARS:
            # Blank / scanned-image page with no extractable text.
            continue

        # Split the page into overlapping windows, on word boundaries.
        start = 0
        chunk_no = 0
        while start < len(text):
            end = start + PDF_CHUNK_CHARS
            if end < len(text):
                # Back up to the last space so we don't cut a word in half.
                space = text.rfind(" ", start, end)
                if space > start + 100:
                    end = space
            body = text[start:end].strip()
            if len(body) >= MIN_PAGE_CHARS:
                chunks.append(
                    Chunk(
                        chunk_id=f"pdf:{pdf_path.name}:{page_no}:{chunk_no}",
                        video_id="",
                        video_title=subject or pdf_path.stem,
                        start_sec=0,
                        end_sec=0,
                        text=f"{pdf_path.name} p.{page_no}\n\n{body}",
                        source_type="pdf",
                        file_name=pdf_path.name,
                        page_no=page_no,
                    )
                )
                chunk_no += 1
            if end >= len(text):
                break
            start = end - PDF_CHUNK_OVERLAP
            if start < 0:
                start = 0

    return chunks


def pdf_file_name(path: str | Path) -> str:
    """Just the file name (with extension), as stored in chunk payloads."""
    return Path(path).name

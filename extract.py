"""Turn an uploaded PDF, Word, Markdown or text file into plain text."""
import io
from pathlib import Path

from docx import Document
from pypdf import PdfReader

UPLOAD_TYPES = {".pdf", ".docx", ".md", ".txt"}


def extract_text(name: str, data: bytes) -> str:
    """Raises ValueError with a message that is safe to show the user."""
    suffix = Path(name).suffix.lower()
    try:
        if suffix == ".pdf":
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise ValueError("This PDF is password-protected.")
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif suffix == ".docx":
            doc = Document(io.BytesIO(data))
            rows = [" | ".join(c.text for c in row.cells) for t in doc.tables for row in t.rows]
            text = "\n".join([p.text for p in doc.paragraphs] + rows)
        else:
            text = data.decode("utf-8")
    except ValueError:
        raise
    except Exception:
        raise ValueError("Could not read this file. It may be damaged or not UTF-8 text.")
    if not text.strip():
        raise ValueError("No readable text found. Scanned PDFs need OCR first.")
    return text

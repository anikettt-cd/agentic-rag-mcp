"""Section-aware chunking: chunks never cross a heading, and each keeps its section title."""
import re
from dataclasses import dataclass

# Markdown headings, numbered headings ("2.1 Setup", "3 Overview") and short ALL-CAPS lines.
# "1. Do this" (a list step, with a period after the number) is deliberately not a heading.
HEADING = re.compile(
    r"^(#{1,6}\s+.+|\d+(?:\.\d+)+\s+[A-Z][^.!?]{2,80}|\d+\s+[A-Z][A-Za-z ,&/\-]{2,60}|[A-Z][A-Z0-9 &/,\-]{3,60})$"
)


@dataclass
class Chunk:
    section: str
    text: str

    @property
    def embed_text(self) -> str:
        return f"{self.section}\n{self.text}" if self.section else self.text


def split_sections(text: str) -> list[tuple[str, str]]:
    sections, title, body = [], "", []

    def close():
        content = " ".join(body).strip()
        if content:
            sections.append((title, content))

    for line in text.splitlines():
        line = line.strip()
        if line and len(line) <= 90 and HEADING.match(line):
            heading = line.lstrip("#").strip()
            if body:
                close()
                title, body = heading, []
            else:  # consecutive headings: keep the hierarchy
                title = f"{title} > {heading}" if title else heading
        elif line:
            body.append(line)
    close()
    return sections


def chunk_document(text: str, size: int = 150, overlap: int = 30) -> list[Chunk]:
    chunks = []
    for title, body in split_sections(text):
        words = body.split()
        for start in range(0, max(len(words) - overlap, 1), size - overlap):
            chunks.append(Chunk(title, " ".join(words[start:start + size])))
    return chunks

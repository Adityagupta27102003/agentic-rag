"""Document loading, section-aware chunking and BM25 retrieval.

BM25 keeps the project dependency-light and fully local. The `Retriever` protocol makes it
easy to swap in a vector store (Chroma, pgvector, ...) or a hybrid retriever later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rank_bm25 import BM25Okapi

STOPWORDS = set(
    "a an and are as at be by can do does for from how i in is it its of on or our the this to was what"
    " when where which who why will with my me we you your there their".split()
)


@dataclass(frozen=True)
class Chunk:
    id: str  # "<file>#<n>", used for citations
    source: str  # file name
    heading: str
    text: str


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[Chunk]: ...


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in tokens:
        if t in STOPWORDS:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]  # crude plural folding: "robots" -> "robot"
        out.append(t)
    return out


def _read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def chunk_text(source: str, text: str, max_chars: int = 1200) -> list[Chunk]:
    """Split on Markdown headings, then on paragraphs if a section is too long.

    Each chunk keeps its heading so it stays understandable on its own.
    """
    sections: list[tuple[str, str]] = []
    heading, buf = "", []
    for line in text.splitlines():
        if line.startswith("#"):
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = line.lstrip("#").strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))

    chunks: list[Chunk] = []
    for heading, body in sections:
        pieces, current = [], ""
        for para in re.split(r"\n\s*\n", body):
            if current and len(current) + len(para) > max_chars:
                pieces.append(current)
                current = ""
            current = f"{current}\n\n{para}".strip()
        if current:
            pieces.append(current)
        for piece in pieces:
            chunks.append(Chunk(id=f"{source}#{len(chunks)}", source=source, heading=heading, text=piece))
    return chunks


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.rglob("*")):
        if path.suffix.lower() in {".md", ".txt", ".pdf"}:
            chunks.extend(chunk_text(path.name, _read(path)))
    if not chunks:
        raise FileNotFoundError(f"No .md/.txt/.pdf documents found in {docs_dir}")
    return chunks


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(f"{c.heading} {c.heading} {c.text}") for c in chunks])

    @classmethod
    def from_dir(cls, docs_dir: Path) -> "BM25Retriever":
        return cls(load_chunks(docs_dir))

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in ranked[:k] if scores[i] > 0]

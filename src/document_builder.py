"""Turn dataset rows into searchable text documents, chunking long records."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class Document:
    doc_id: str
    row_id: int
    chunk_index: int
    chunk_count: int
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


def row_to_text(row: dict[str, str]) -> str:
    """One 'column: value' line per field; missing fields are omitted."""
    return "\n".join(f"{column.replace('_', ' ')}: {value}" for column, value in row.items())


def chunk_text(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    """Split on whitespace into overlapping chunks no longer than `size` characters."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    start = 0
    while True:
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
            if cut > start + overlap:
                end = cut
        chunks.append(text[start:end].strip())
        if end >= len(text):
            return chunks
        start = end - overlap
        boundary = text.find(" ", start, end)
        if boundary != -1:
            start = boundary + 1


def build_documents(frame: pd.DataFrame, size: int = 700, overlap: int = 100) -> list[Document]:
    documents: list[Document] = []
    for row_id, row in frame.iterrows():
        values = {str(k): str(v) for k, v in row.items() if pd.notna(v)}
        chunks = chunk_text(row_to_text(values), size, overlap)
        digest = hashlib.sha256(row_to_text(values).encode()).hexdigest()[:8]
        for index, chunk in enumerate(chunks):
            documents.append(Document(
                doc_id=f"row{row_id}-c{index}-{digest}",
                row_id=int(row_id),
                chunk_index=index,
                chunk_count=len(chunks),
                text=chunk,
                metadata=values,
            ))
    return documents

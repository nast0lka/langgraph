import os

from docx import Document as DocxDocument

from .config import rag_config
from .embeddings import get_embedder
from .vector_store import VectorStore


def _load_paragraphs(path: str) -> list[tuple[list[str], str]]:
    doc = DocxDocument(path)
    items: list[tuple[list[str], str]] = []
    headings: list[str] = []
    for p in doc.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        style = (p.style.name or "").lower()
        if style.startswith("heading") or style.startswith("заголовок"):
            digits = "".join(ch for ch in (p.style.name or "") if ch.isdigit())
            level = int(digits) if digits else 1
            headings = headings[: level - 1] + [text]
        else:
            items.append((list(headings), text))
    return items


def _make_chunk(head: str, texts: list[str], path: str) -> dict:
    body = "\n".join(texts)
    text = f"Раздел: {head}\n{body}" if head else body
    return {"text": text, "meta": {"section": head, "file": os.path.basename(path)}}


def load_docx_chunks(path: str, chunk_size: int) -> list[dict]:
    items = _load_paragraphs(path)
    chunks: list[dict] = []
    cur_head: str | None = None
    cur_texts: list[str] = []
    size = 0
    for headings, text in items:
        key = " > ".join(headings)
        if cur_texts and (key != cur_head or size + len(text) > chunk_size):
            chunks.append(_make_chunk(cur_head or "", cur_texts, path))
            cur_texts, size = [], 0
        if not cur_texts:
            cur_head = key
        cur_texts.append(text)
        size += len(text)
    if cur_texts:
        chunks.append(_make_chunk(cur_head or "", cur_texts, path))
    return chunks


class DocxRAG:
    def __init__(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"не найден docx-файл: {path}")
        chunks = load_docx_chunks(path, rag_config.chunk_size)
        if not chunks:
            raise ValueError(f"в файле {path} нет текста")
        self.store = VectorStore(
            [c["text"] for c in chunks],
            [c["meta"] for c in chunks],
            get_embedder(),
        )

    def retrieve(self, query: str, k: int) -> list[dict]:
        return self.store.search(query, k)
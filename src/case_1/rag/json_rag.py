import json
import os
from collections.abc import Iterator

from .embeddings import get_embedder
from .vector_store import VectorStore


def _flatten(obj, prefix: str = "") -> Iterator[tuple[str, object]]:
    if isinstance(obj, dict):
        for key, value in obj.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            yield from _flatten(value, child)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _flatten(value, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def load_json_docs(path: str, max_value_len: int = 400) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    docs: list[dict] = []
    for doc_path, value in _flatten(data):
        text_value = str(value)
        if len(text_value) > max_value_len:
            text_value = text_value[:max_value_len] + "..."
        docs.append({"text": f"{doc_path} = {text_value}", "meta": {"path": doc_path}})
    return docs


class JsonRAG:
    def __init__(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"не найден json-файл: {path}")
        docs = load_json_docs(path)
        if not docs:
            raise ValueError(f"в файле {path} нет данных")
        self.store = VectorStore(
            [d["text"] for d in docs],
            [d["meta"] for d in docs],
            get_embedder(),
        )

    def retrieve(self, query: str, k: int) -> list[dict]:
        return self.store.search(query, k)

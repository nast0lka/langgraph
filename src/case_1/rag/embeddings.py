import hashlib
import math
import re

import numpy as np
from langchain_openai import OpenAIEmbeddings

from .config import rag_config

_TOKEN_RE = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class LocalTFIDFEmbedder:
    def __init__(self, max_vocab: int = 2048):
        self.max_vocab = max_vocab
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def fit(self, texts: list[str]) -> None:
        docs = [_tokens(t) for t in texts]
        df: dict[str, int] = {}
        for doc in docs:
            for tok in set(doc):
                df[tok] = df.get(tok, 0) + 1
        vocab = sorted(df, key=df.get, reverse=True)[: self.max_vocab]
        self.vocab = {tok: i for i, tok in enumerate(vocab)}
        n = max(len(docs), 1)
        self.idf = np.ones(self.max_vocab, dtype=np.float32)
        for tok, document_frequency in df.items():
            index = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "little") % self.max_vocab
            self.idf[index] = max(
                self.idf[index],
                math.log((n + 1) / (document_frequency + 1)) + 1.0,
            )

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.max_vocab, dtype=np.float32)
        if not self.vocab or self.idf is None:
            return vec
        for tok in _tokens(text):
            idx = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "little") % self.max_vocab
            vec[idx] += 1.0
        vec *= self.idf
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t).tolist() for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text).tolist()

    def state(self) -> dict:
        """Состояние словаря/IDF, чтобы поиск использовал ту же модель."""
        return {
            "max_vocab": self.max_vocab,
            "vocab": self.vocab,
            "idf": None if self.idf is None else self.idf.tolist(),
        }

    def load_state(self, state: dict) -> None:
        self.vocab = {str(key): int(value) for key, value in (state.get("vocab") or {}).items()}
        idf = state.get("idf")
        self.idf = None if idf is None else np.asarray(idf, dtype=np.float32)
        self.max_vocab = (
            int(self.idf.shape[0]) if self.idf is not None else int(state.get("max_vocab", self.max_vocab))
        )


def get_embedder():
    if rag_config.embed_provider == "openai":
        return OpenAIEmbeddings(
            model=rag_config.embed_model, api_key=rag_config.openai_api_key
        )
    return LocalTFIDFEmbedder()

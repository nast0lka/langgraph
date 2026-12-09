import sqlite3
from pathlib import Path
from typing import Iterator

from .config import rag_config
from .embeddings import get_embedder
from .vector_store import _DB_SUFFIX, SQLiteVecStore


class LocalVectorRAG:
    def __init__(
        self,
        db_dir: str | Path | None = None,
        embedder=None,
        min_score: float | None = None,
    ):
        self.db_dir = (
            Path(db_dir).expanduser().resolve()
            if db_dir is not None
            else Path(rag_config.vector_db_dir).expanduser().resolve()
        )
        self._embedder = embedder
        self.min_score = min_score
        self.stores = self._discover()

    def _discover(self) -> list[SQLiteVecStore]:
        if not self.db_dir.is_dir():
            return []
        stores: list[SQLiteVecStore] = []
        for path in sorted(self.db_dir.glob(f"*{_DB_SUFFIX}")):
            try:
                embedder = (
                    self._embedder if self._embedder is not None else get_embedder()
                )
                store = SQLiteVecStore(
                    path, embedder=embedder, min_score=self.min_score
                )
                if store.directory:
                    stores.append(store)
            except (OSError, sqlite3.DatabaseError, ValueError):
                continue
        return stores

    def retrieve(self, query: str, k: int | None = None) -> list[dict]:
        limit = int(k if k is not None else rag_config.top_k)
        hits: list[dict] = []
        for store in self.stores:
            hits.extend(store.search(query, limit))
        hits.sort(key=lambda hit: hit["score"], reverse=True)
        return hits[:limit]

    search = retrieve

    def iter_sources(self) -> Iterator[tuple[str, str, SQLiteVecStore]]:
        used: dict[str, int] = {}
        for store in self.stores:
            info = store.summary()
            directory = info.get("directory") or str(store.db_path)
            name = Path(directory).name or "root"
            count = used.get(name, 0) + 1
            used[name] = count
            key = name if count == 1 else f"{name}-{count}"
            description = (
                f"Каталог {directory}: "
                f"{info.get('files', 0)} файлов, "
                f"{info.get('chunks', 0)} фрагментов"
            )
            yield key, description, store

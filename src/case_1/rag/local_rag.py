import heapq
import logging
import sqlite3
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from itertools import chain
from pathlib import Path

from .config import get_embedder, rag_config
from .vector_store import (
    _DB_SUFFIX,
    SearchHit,
    SQLiteVecStore,
    _normalize_query,
)

log = logging.getLogger(__name__)


def format_hits(
    hits: Sequence[SearchHit],
    max_chars: int = 6000,
    per_hit_chars: int = 1500,
) -> str:
    """Склеивает топ-фрагменты в текст с источниками, укладываясь в бюджет символов."""
    blocks: list[str] = []
    used = 0
    for number, hit in enumerate(hits, start=1):
        meta = hit.get("meta") or {}
        location = meta.get("file", "?")
        if meta.get("table"):
            location += f" / {meta['table']}"
        body = hit["text"].strip()[:per_hit_chars]
        block = f"[{number}] {location} (score {hit['score']:.2f})\n{body}"
        if used + len(block) > max_chars:
            if not blocks:  # хотя бы один фрагмент отдаём
                blocks.append(block[:max_chars])
            break
        blocks.append(block)
        used += len(block) + 2
    return "\n\n".join(blocks)


class LocalVectorRAG:
    def __init__(
        self,
        db_dir: str | Path | None = None,
        embedder=None,
        min_score: float | None = None,
    ):
        self.db_dir = Path(db_dir or rag_config.vector_db_dir).expanduser().resolve()
        self._embedder = embedder
        self.min_score = min_score
        self.stores = self._discover()

    @cached_property
    def embedder(self):
        return self._embedder if self._embedder is not None else get_embedder()

    def _discover(self) -> list[SQLiteVecStore]:
        if not self.db_dir.is_dir():
            return []
        stores: list[SQLiteVecStore] = []
        for path in sorted(self.db_dir.glob(f"*{_DB_SUFFIX}")):
            store = SQLiteVecStore(
                path, embedder=self._embedder, min_score=self.min_score
            )
            if store.directory:  # эмбеддер не нужен, модель не грузится
                stores.append(store)
        return stores

    def _select(self, db_path: str | Path | None) -> list[SQLiteVecStore]:
        if db_path is None:
            return self.stores
        target = Path(db_path).expanduser().resolve()
        return [store for store in self.stores if store.db_path == target]

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        db_path: str | Path | None = None,
    ) -> list[SearchHit]:
        limit = int(k if k is not None else rag_config.top_k)
        stores = self._select(db_path)
        if limit <= 0 or not stores:
            return []

        query_vector = _normalize_query(
            self.embedder.embed_query(query)
        )  # ОДИН раз

        def run(store: SQLiteVecStore) -> list[SearchHit]:
            try:
                return store.search_vector(query_vector, limit)
            except (ValueError, sqlite3.DatabaseError) as exc:
                log.warning("Пропускаю %s: %s", store.db_path.name, exc)
                return []

        if len(stores) == 1:
            results = [run(stores[0])]
        else:
            with ThreadPoolExecutor(min(len(stores), 8)) as pool:
                results = list(pool.map(run, stores))

        return heapq.nlargest(
            limit, chain.from_iterable(results), key=lambda h: h["score"]
        )

    search = retrieve

    def retrieve_text(
        self,
        query: str,
        k: int | None = None,
        max_chars: int = 6000,
        db_path: str | Path | None = None,
    ) -> str:
        """Топ-k фрагментов одной строкой, готовой для подстановки в промпт."""
        hits = self.retrieve(query, k, db_path=db_path)
        return format_hits(hits, max_chars=max_chars) if hits else ""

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
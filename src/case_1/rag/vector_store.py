import hashlib
import json
import logging
import re
import sqlite3
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import sqlite_vec

from .config import get_embedder, rag_config
from .loaders import Chunk, _file_digest, _iter_files, _load_chunks

log = logging.getLogger(__name__)

_DB_SUFFIX = ".sqlite3"


class SearchHit(TypedDict):
    text: str
    meta: dict[str, Any]
    score: float


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._-")
    return cleaned or "dir"


def database_path(directory: str | Path, db_dir: str | Path | None = None) -> Path:
    root = Path(directory).expanduser().resolve()
    base = (
        Path(db_dir).expanduser().resolve()
        if db_dir is not None
        else Path(rag_config.vector_db_dir).expanduser().resolve()
    )
    digest = hashlib.sha1(str(root).encode("utf-8")).hexdigest()[:10]
    return base / f"{_slug(root.name or 'root')}-{digest}{_DB_SUFFIX}"


DB_ALIASES: dict[str, Path] = {
    "docs": database_path("data/docs"),
    "json": database_path("data/json"),
    "db": database_path("data/db"),
}


def resolve_db(name_or_path: str | Path) -> Path:
    """Сопоставляет имя БД с путём к её файлу; иначе трактует значение как путь."""
    if isinstance(name_or_path, Path):
        return name_or_path
    return DB_ALIASES.get(name_or_path, Path(name_or_path))


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class IndexStats:
    directory: str
    db_path: str
    files: int = 0
    indexed: int = 0
    skipped: int = 0
    removed: int = 0
    chunks: int = 0


@dataclass
class _Pending:
    rel: str
    digest: str
    mtime_ns: int
    size: int
    chunks: list[Chunk]


def _normalize_query(vector) -> np.ndarray:
    vec = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class SQLiteVecStore:
    def __init__(
        self,
        db_path: str | Path,
        embedder=None,
        min_score: float | None = None,
    ):
        self.db_path = resolve_db(db_path)
        self._embedder = embedder  # ленивая инициализация
        self.min_score = rag_config.min_score if min_score is None else min_score
        self._directory: str | None = None

    @cached_property
    def embedder(self):  # pyright: ignore[reportUnknownParameterType]
        return self._embedder if self._embedder is not None else get_embedder()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]

    @property
    def directory(self) -> str | None:
        if self._directory is None:
            if not self.db_path.exists():
                return None
            try:
                with closing(self._connect()) as connection:
                    self._directory = self._read_meta(connection).get("directory")
            except sqlite3.DatabaseError:
                return None
        return self._directory

    def summary(self) -> dict[str, Any]:
        with closing(self._connect()) as connection:
            meta = self._read_meta(connection)
            return {
                "directory": meta.get("directory"),
                "directory_name": meta.get("directory_name"),
                "files": self._count(connection, "indexed_files"),
                "chunks": self._count(connection, "chunks"),
                "dimensions": meta.get("dimensions"),
                "updated_at": meta.get("updated_at"),
            }

    # --- соединение ---------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)
        _ = connection.execute("PRAGMA journal_mode = WAL")
        _ = connection.execute("PRAGMA synchronous = NORMAL")
        _ = connection.execute("PRAGMA temp_store = MEMORY")
        return connection

    @staticmethod
    def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
        return (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (name,),
            ).fetchone()
            is not None
        )

    def _count(self, connection: sqlite3.Connection, table: str) -> int:
        if not self._table_exists(connection, table):
            return 0
        return int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])  # pyright: ignore[reportAny]

    def _read_meta(self, connection: sqlite3.Connection) -> dict[str, str]:
        if not self._table_exists(connection, "store_meta"):
            return {}
        return dict(connection.execute("SELECT key, value FROM store_meta"))

    def _write_meta(self, connection: sqlite3.Connection, **values: object) -> None:
        _ = connection.execute(
            "CREATE TABLE IF NOT EXISTS store_meta ("  # pyright: ignore[reportImplicitStringConcatenation]
            "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        _ = connection.executemany(
            "INSERT INTO store_meta(key, value) VALUES (?, ?) "  # pyright: ignore[reportImplicitStringConcatenation]
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [(key, str(value)) for key, value in values.items()],
        )

    def _create_base_tables(self, connection: sqlite3.Connection) -> None:
        _ = connection.execute(
            "CREATE TABLE IF NOT EXISTS store_meta ("  # pyright: ignore[reportImplicitStringConcatenation]
            "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        _ = connection.execute(
            "CREATE TABLE IF NOT EXISTS indexed_files ("  # pyright: ignore[reportImplicitStringConcatenation]
            "file TEXT PRIMARY KEY, file_hash TEXT NOT NULL, "
            "chunks INTEGER NOT NULL, updated_at TEXT NOT NULL, "
            "mtime_ns INTEGER, size INTEGER)"
        )
        # миграция старых БД
        cols = {r[1] for r in connection.execute("PRAGMA table_info(indexed_files)")}
        for name in ("mtime_ns", "size"):
            if name not in cols:
                _ = connection.execute(
                    f"ALTER TABLE indexed_files ADD COLUMN {name} INTEGER"
                )
        _ = connection.execute(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "chunk_id INTEGER PRIMARY KEY, file TEXT NOT NULL, "
            "text TEXT NOT NULL, meta_json TEXT NOT NULL)"
        )
        _ = connection.execute("CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file)")

    def _drop_schema(self, connection: sqlite3.Connection) -> None:
        for table in ("vec_chunks", "chunks", "indexed_files", "store_meta"):
            connection.execute(f"DROP TABLE IF EXISTS {table}")

    def _read_dimensions(self, connection: sqlite3.Connection) -> int | None:
        raw = self._read_meta(connection).get("dimensions")
        if raw:
            return int(raw)
        row = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'vec_chunks'"
        ).fetchone()
        if row and row[0]:
            match = re.search(r"float\[(\d+)\]", row[0])
            if match:
                return int(match.group(1))
        return None

    def _ensure_vector_schema(
        self, connection: sqlite3.Connection, dimensions: int
    ) -> None:
        existing = self._read_dimensions(connection)
        if existing is not None and existing != dimensions:
            raise ValueError(
                f"Размерность эмбеддингов для {self.db_path} изменилась: "  # pyright: ignore[reportImplicitStringConcatenation]
                f"{existing} -> {dimensions}. Переиндексируйте каталог с --rebuild"
            )
        if not self._table_exists(connection, "vec_chunks"):
            _ = connection.execute(
                f"CREATE VIRTUAL TABLE vec_chunks USING vec0("  # pyright: ignore[reportImplicitStringConcatenation]
                f"embedding float[{dimensions}] distance_metric=cosine)"
            )
            self._write_meta(connection, dimensions=dimensions)

    def _provider_name(self) -> str:
        return self.embedder.__class__.__name__

    def _model_name(self) -> str:
        return str(getattr(self.embedder, "model", "unknown"))

    def _check_embedder(self, meta: dict[str, str]) -> None:
        old_provider = meta.get("provider")
        old_model = meta.get("model")
        if not old_provider:
            return
        provider = self._provider_name()
        model = self._model_name()
        if old_provider != provider or old_model != model:
            raise ValueError(
                f"БД {self.db_path} создана эмбеддером {old_provider}/{old_model}, "
                f"а текущий — {provider}/{model}. "
                "Переиндексируйте каталог с --rebuild"
            )

    # --- индексация ---------------------------------------------------------
    def index_directory(
        self, directory: str | Path, rebuild: bool = False
    ) -> IndexStats:
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"Каталог не найден: {root}")

        stats = IndexStats(directory=str(root), db_path=str(self.db_path))
        connection = self._connect()
        try:
            if rebuild:
                self._drop_schema(connection)
                connection.commit()
            self._create_base_tables(connection)

            stored = {
                row[0]: (row[1], row[2], row[3])  # hash, mtime_ns, size
                for row in connection.execute(
                    "SELECT file, file_hash, mtime_ns, size FROM indexed_files"
                )
            }
            if stored and not rebuild:
                self._check_embedder(self._read_meta(connection))

            force = rebuild or not self._table_exists(connection, "vec_chunks")

            # 1) быстрый скан: хэш считаем только если изменились mtime/size
            seen: set[str] = set()
            todo: list[tuple[str, Path, str, int, int]] = []
            touched: list[tuple[int, int, str]] = []
            for path in _iter_files(root, self.db_path.parent):
                rel = path.relative_to(root).as_posix()
                try:
                    st = path.stat()
                except OSError:
                    continue
                seen.add(rel)
                old = stored.get(rel)
                if (
                    not force
                    and old
                    and (old[1], old[2]) == (st.st_mtime_ns, st.st_size)
                ):
                    stats.skipped += 1
                    continue
                try:
                    digest = _file_digest(path)
                except OSError:
                    continue
                if not force and old and old[0] == digest:
                    touched.append((st.st_mtime_ns, st.st_size, rel))
                    stats.skipped += 1
                    continue
                todo.append((rel, path, digest, st.st_mtime_ns, st.st_size))
            stats.files = len(seen)

            if touched:
                _ = connection.executemany(
                    "UPDATE indexed_files SET mtime_ns = ?, size = ? WHERE file = ?",
                    touched,
                )

            # 2) потоковая индексация: чанки копим до размера батча,
            #    эмбеддим пачкой (в т.ч. через границы файлов), коммитим
            threshold = max(1, rag_config.embed_batch_size)
            pending: list[_Pending] = []
            pending_chunks = 0

            for rel, path, digest, mtime_ns, size in todo:
                try:
                    chunks = _load_chunks(path, rel)
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    RuntimeError,
                    sqlite3.DatabaseError,
                ) as exc:
                    log.warning("Не удалось разобрать %s: %s", path, exc)
                    chunks = []

                if not chunks:
                    if rel in stored:
                        self._delete_chunks(connection, rel)
                        _ = connection.execute(
                            "DELETE FROM indexed_files WHERE file = ?", (rel,)
                        )
                        stats.removed += 1
                    else:
                        stats.skipped += 1
                    continue

                pending.append(_Pending(rel, digest, mtime_ns, size, chunks))
                pending_chunks += len(chunks)
                if pending_chunks >= threshold:
                    self._flush(connection, pending, root, stats)
                    pending, pending_chunks = [], 0

            if pending:
                self._flush(connection, pending, root, stats)

            for rel in (r for r in stored if r not in seen):
                self._delete_chunks(connection, rel)
                connection.execute("DELETE FROM indexed_files WHERE file = ?", (rel,))
                stats.removed += 1

            self._write_meta(
                connection,
                directory=str(root),
                directory_name=root.name or str(root),
                updated_at=_now(),
            )
            connection.commit()
            stats.chunks = self._count(connection, "chunks")
            return stats
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _flush(
        self,
        connection: sqlite3.Connection,
        pending: list[_Pending],
        root: Path,
        stats: IndexStats,
    ) -> None:
        texts = [c["text"] for p in pending for c in p.chunks]
        vectors = self._embed_texts(texts)
        self._ensure_vector_schema(connection, int(vectors.shape[1]))

        for p in pending:
            self._delete_chunks(connection, p.rel)
        next_id = connection.execute(
            "SELECT COALESCE(MAX(chunk_id), 0) + 1 FROM chunks"
        ).fetchone()[0]

        chunk_rows, vec_rows, file_rows = [], [], []
        offset = 0
        now = _now()
        for p in pending:
            for chunk, vector in zip(
                p.chunks, vectors[offset : offset + len(p.chunks)], strict=True
            ):
                chunk_rows.append(  # pyright: ignore[reportUnknownMemberType]
                    (
                        next_id,
                        p.rel,
                        chunk["text"],
                        json.dumps(chunk["meta"], ensure_ascii=False),
                    )
                )
                vec_rows.append((next_id, vector.tobytes()))  # float32, без struct.pack  # pyright: ignore[reportUnknownMemberType]
                next_id += 1
            offset += len(p.chunks)
            file_rows.append((p.rel, p.digest, len(p.chunks), now, p.mtime_ns, p.size))  # pyright: ignore[reportUnknownMemberType]

        _ = connection.executemany(
            "INSERT INTO chunks(chunk_id, file, text, meta_json) VALUES (?, ?, ?, ?)",
            chunk_rows,  # pyright: ignore[reportUnknownArgumentType]
        )
        _ = connection.executemany(
            "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)", vec_rows
        )
        _ = connection.executemany(
            "INSERT INTO indexed_files(file, file_hash, chunks, updated_at, mtime_ns, size) "  # pyright: ignore[reportImplicitStringConcatenation]
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(file) DO UPDATE SET "
            "file_hash = excluded.file_hash, chunks = excluded.chunks, "
            "updated_at = excluded.updated_at, mtime_ns = excluded.mtime_ns, "
            "size = excluded.size",
            file_rows,
        )
        self._write_meta(
            connection, provider=self._provider_name(), model=self._model_name()
        )
        connection.commit()  # прогресс не теряется при сбое
        stats.indexed += len(pending)

    def _embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        batch_size = max(1, rag_config.embed_batch_size)
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            part = list(texts[start : start + batch_size])
            vectors = np.asarray(self.embedder.embed_documents(part), dtype=np.float32)
            if vectors.ndim != 2:
                raise ValueError("embed_documents() должен возвращать двумерный массив")
            batches.append(vectors)
        matrix = np.vstack(batches)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def _delete_chunks(self, connection: sqlite3.Connection, rel: str) -> None:
        ids = [
            row[0]
            for row in connection.execute(
                "SELECT chunk_id FROM chunks WHERE file = ?", (rel,)
            )
        ]
        if ids:
            _ = connection.executemany(
                "DELETE FROM vec_chunks WHERE rowid = ?",
                [(chunk_id,) for chunk_id in ids],
            )
        _ = connection.execute("DELETE FROM chunks WHERE file = ?", (rel,))

    # --- поиск --------------------------------------------------------------
    def search(self, query: str, k: int | None = None) -> list[SearchHit]:
        """Для одиночного использования. Для нескольких БД см. LocalVectorRAG."""
        vec = _normalize_query(self.embedder.embed_query(query))  # pyright: ignore[reportUnknownMemberType]
        return self.search_vector(vec, k)

    def search_vector(
        self, query_vector: np.ndarray, k: int | None = None
    ) -> list[SearchHit]:
        limit = int(k if k is not None else rag_config.top_k)
        if limit <= 0 or not self.db_path.exists():
            return []

        connection = self._connect()
        try:
            if not self._table_exists(connection, "vec_chunks"):
                return []
            dimensions = self._read_dimensions(connection)
            if dimensions is not None and query_vector.shape[0] != dimensions:
                raise ValueError(
                    f"Размерность запроса ({query_vector.shape[0]}) не совпадает "  # pyright: ignore[reportImplicitStringConcatenation]
                    f"с БД {self.db_path} ({dimensions}). Переиндексируйте с --rebuild"
                )

            rows = connection.execute(
                "WITH knn AS ("  # pyright: ignore[reportImplicitStringConcatenation]
                "  SELECT rowid, distance FROM vec_chunks "
                "  WHERE embedding MATCH ? AND k = ?) "
                "SELECT c.file, c.text, c.meta_json, knn.distance "
                "FROM knn JOIN chunks c ON c.chunk_id = knn.rowid "
                "ORDER BY knn.distance",
                (np.ascontiguousarray(query_vector, dtype=np.float32).tobytes(), limit),
            ).fetchall()
        finally:
            connection.close()

        hits: list[SearchHit] = []
        for file, text, meta_json, distance in rows:
            score = 1.0 - float(distance)
            if score <= self.min_score:
                break  # строки отсортированы, дальше только хуже
            try:
                meta = json.loads(meta_json)
            except json.JSONDecodeError:
                meta = {}
            meta.setdefault("file", file)
            hits.append({"text": text, "meta": meta, "score": score})
        return hits

    retrieve = search


def index_directories(
    directories: Iterable[str | Path],
    db_dir: str | Path | None = None,
    embedder=None,
    rebuild: bool = False,
) -> dict[str, IndexStats]:
    active_embedder = embedder if embedder is not None else get_embedder()
    result: dict[str, IndexStats] = {}
    for directory in directories:
        store = SQLiteVecStore(
            database_path(directory, db_dir), embedder=active_embedder
        )
        stats = store.index_directory(directory, rebuild=rebuild)
        result[stats.directory] = stats
    return result
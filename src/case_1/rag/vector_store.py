import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import sqlite_vec

from .config import rag_config
from .embeddings import get_embedder
from .loaders import _file_digest, _iter_files, _load_chunks

_DB_SUFFIX = ".sqlite3"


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


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class IndexStats:
    directory: str
    db_path: str
    files: int = 0
    indexed: int = 0
    skipped: int = 0
    removed: int = 0
    chunks: int = 0


class SQLiteVecStore:
    def __init__(
        self,
        db_path: str | Path,
        embedder=None,
        min_score: float | None = None,
    ):
        self.db_path = Path(db_path)
        self.embedder = embedder if embedder is not None else get_embedder()
        self.min_score = rag_config.min_score if min_score is None else min_score
        self._directory: str | None = None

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

    def summary(self) -> dict:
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

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path)
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)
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
        return int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    def _read_meta(self, connection: sqlite3.Connection) -> dict[str, str]:
        if not self._table_exists(connection, "store_meta"):
            return {}
        return dict(connection.execute("SELECT key, value FROM store_meta"))

    def _write_meta(self, connection: sqlite3.Connection, **values: object) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS store_meta ("
            "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO store_meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [(key, str(value)) for key, value in values.items()],
        )

    def _create_base_tables(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS store_meta ("
            "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS indexed_files ("
            "file TEXT PRIMARY KEY, "
            "file_hash TEXT NOT NULL, "
            "chunks INTEGER NOT NULL, "
            "updated_at TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "chunk_id INTEGER PRIMARY KEY, "
            "file TEXT NOT NULL, "
            "text TEXT NOT NULL, "
            "meta_json TEXT NOT NULL)"
        )
        connection.execute("CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file)")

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
                f"Размерность эмбеддингов для {self.db_path} изменилась: "
                f"{existing} -> {dimensions}. Переиндексируйте каталог с --rebuild"
            )
        if not self._table_exists(connection, "vec_chunks"):
            connection.execute(
                f"CREATE VIRTUAL TABLE vec_chunks USING vec0("
                f"embedding float[{dimensions}] distance_metric=cosine)"
            )
            self._write_meta(connection, dimensions=dimensions)

    def _provider_name(self) -> str:
        return self.embedder.__class__.__name__

    def _model_name(self) -> str:
        return str(getattr(self.embedder, "model", "local-tfidf"))

    def _embedder_is_fitted(self) -> bool:
        return hasattr(self.embedder, "fit") and hasattr(self.embedder, "state")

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

    def _save_embedder_state(self, connection: sqlite3.Connection) -> None:
        if not self._embedder_is_fitted():
            return
        state = self.embedder.state()
        self._write_meta(connection, local_state=json.dumps(state, ensure_ascii=False))

    def _load_embedder_state(self, connection: sqlite3.Connection) -> None:
        if not hasattr(self.embedder, "load_state"):
            return
        raw = self._read_meta(connection).get("local_state")
        if not raw:
            return
        try:
            state = json.loads(raw)
        except json.JSONDecodeError:
            return
        self.embedder.load_state(state)

    def index_directory(self, directory: str | Path, rebuild: bool = False) -> IndexStats:
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"Каталог не найден: {root}")

        stats = IndexStats(directory=str(root), db_path=str(self.db_path))
        connection = self._connect()
        try:
            if rebuild:
                self._drop_schema(connection)
            self._create_base_tables(connection)

            stored = {
                row[0]: (row[1], int(row[2]))
                for row in connection.execute(
                    "SELECT file, file_hash, chunks FROM indexed_files"
                )
            }

            entries: list[tuple[str, Path, str, bool]] = []
            seen: set[str] = set()
            for path in _iter_files(root, self.db_path.parent):
                rel = path.relative_to(root).as_posix()
                try:
                    digest = _file_digest(path)
                except OSError:
                    continue
                seen.add(rel)
                changed = rebuild or stored.get(rel, (None, 0))[0] != digest
                entries.append((rel, path, digest, changed))

            stats.files = len(entries)
            stale = [rel for rel in stored if rel not in seen]
            has_vectors = self._table_exists(connection, "vec_chunks")

            if not rebuild and has_vectors and not any(e[3] for e in entries) and not stale:
                self._check_embedder(self._read_meta(connection))
                stats.skipped = stats.files
                stats.chunks = self._count(connection, "chunks")
                return stats

            meta = self._read_meta(connection)
            if not rebuild and (has_vectors or stored):
                self._check_embedder(meta)

            full_reindex = rebuild or not has_vectors or self._embedder_is_fitted()
            changed_files = {
                rel
                for rel, _, _, changed in entries
                if changed or full_reindex
            }

            chunks_by_file: dict[str, list[dict]] = {}
            for rel, path, _, _ in entries:
                if rel not in changed_files:
                    continue
                try:
                    chunks_by_file[rel] = _load_chunks(path, rel)
                except Exception:
                    chunks_by_file[rel] = []

            if self._embedder_is_fitted():
                corpus = [
                    chunk["text"]
                    for rel in changed_files
                    for chunk in chunks_by_file.get(rel, [])
                ]
                if corpus:
                    self.embedder.fit(corpus)
                    self._save_embedder_state(connection)

            for rel, path, digest, _ in entries:
                if rel not in changed_files:
                    stats.skipped += 1
                    continue
                chunks = chunks_by_file.get(rel, [])
                if not chunks:
                    if rel in stored:
                        self._delete_chunks(connection, rel)
                        connection.execute(
                            "DELETE FROM indexed_files WHERE file = ?", (rel,)
                        )
                        stats.removed += 1
                    else:
                        stats.skipped += 1
                    continue

                vectors = self._embed_texts([chunk["text"] for chunk in chunks])
                self._ensure_vector_schema(connection, int(vectors.shape[1]))
                self._delete_chunks(connection, rel)
                self._insert_chunks(connection, rel, chunks, vectors)
                connection.execute(
                    "INSERT INTO indexed_files(file, file_hash, chunks, updated_at) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(file) DO UPDATE SET "
                    "file_hash = excluded.file_hash, "
                    "chunks = excluded.chunks, "
                    "updated_at = excluded.updated_at",
                    (rel, digest, len(chunks), _now()),
                )
                stats.indexed += 1

            for rel in stale:
                self._delete_chunks(connection, rel)
                connection.execute("DELETE FROM indexed_files WHERE file = ?", (rel,))
                stats.removed += 1

            self._write_meta(
                connection,
                directory=str(root),
                directory_name=root.name or str(root),
                provider=self._provider_name(),
                model=self._model_name(),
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

    def _embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        batch_size = max(1, rag_config.embed_batch_size)
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            part = list(texts[start : start + batch_size])
            vectors = np.asarray(
                self.embedder.embed_documents(part), dtype=np.float32
            )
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
            connection.executemany(
                "DELETE FROM vec_chunks WHERE rowid = ?",
                [(chunk_id,) for chunk_id in ids],
            )
        connection.execute("DELETE FROM chunks WHERE file = ?", (rel,))

    @staticmethod
    def _insert_chunks(
        connection: sqlite3.Connection,
        rel: str,
        chunks: Sequence[dict],
        vectors: np.ndarray,
    ) -> None:
        for chunk, vector in zip(chunks, vectors, strict=True):
            cursor = connection.execute(
                "INSERT INTO chunks(file, text, meta_json) VALUES (?, ?, ?)",
                (rel, chunk["text"], json.dumps(chunk["meta"], ensure_ascii=False)),
            )
            chunk_id = int(cursor.lastrowid)
            connection.execute(
                "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                (chunk_id, sqlite_vec.serialize_float32(vector.tolist())),
            )

    def search(self, query: str, k: int | None = None) -> list[dict]:
        limit = int(k if k is not None else rag_config.top_k)
        if limit <= 0 or not self.db_path.exists():
            return []

        connection = self._connect()
        try:
            if not self._table_exists(connection, "vec_chunks"):
                return []
            self._load_embedder_state(connection)

            query_vector = np.asarray(
                self.embedder.embed_query(query), dtype=np.float32
            ).reshape(-1)
            dimensions = self._read_dimensions(connection)
            if dimensions is not None and query_vector.shape[0] != dimensions:
                raise ValueError(
                    f"Размерность запроса ({query_vector.shape[0]}) не совпадает "
                    f"с БД {self.db_path} ({dimensions}). "
                    "Проверьте EMBED_PROVIDER/EMBED_MODEL и переиндексируйте"
                )
            norm = float(np.linalg.norm(query_vector))
            if norm > 0:
                query_vector = query_vector / norm

            candidate_count = max(limit * 10, 100)
            rows = connection.execute(
                "SELECT rowid, distance FROM vec_chunks "
                "WHERE embedding MATCH ? AND k = ?",
                (
                    sqlite_vec.serialize_float32(query_vector.tolist()),
                    candidate_count,
                ),
            ).fetchall()
            if not rows:
                return []

            ids = [int(row[0]) for row in rows]
            placeholders = ",".join("?" for _ in ids)
            documents = {
                row[0]: row
                for row in connection.execute(
                    f"SELECT chunk_id, file, text, meta_json FROM chunks "
                    f"WHERE chunk_id IN ({placeholders})",
                    ids,
                )
            }

            hits: list[dict] = []
            for chunk_id, distance in rows:
                document = documents.get(chunk_id)
                if document is None:
                    continue
                score = 1.0 - float(distance)
                if score <= self.min_score:
                    continue
                _, file, text, meta_json = document
                try:
                    meta = json.loads(meta_json)
                except json.JSONDecodeError:
                    meta = {}
                meta.setdefault("file", file)
                hits.append({"text": text, "meta": meta, "score": score})
                if len(hits) >= limit:
                    break
            return hits
        finally:
            connection.close()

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

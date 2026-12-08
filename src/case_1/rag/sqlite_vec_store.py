"""Локальное векторное хранилище на SQLite-vec.

Модуль работает в двух режимах:

1. **Индексирование** (офлайн). Для каждого переданного каталога создаётся
   отдельная БД в ``VECTOR_DB_DIR``. Все поддерживаемые файлы рекурсивно
   читаются, режутся на фрагменты и эмбеддятся. Повторный запуск не
   пересчитывает эмбеддинги для неизменившихся файлов.

2. **Поиск** (онлайн). :class:`LocalVectorRAG` открывает готовые БД и по
   запросу возвращает top-K релевантных фрагментов. Загружать отдельные
   файлы в RAG больше не нужно — только передать запрос.

Примеры::

    # индексация: у каждого каталога будет своя БД
    python -m case_1.rag.sqlite_vec_store --dirs data/docs data/json data/db

    # проверка поиска по готовым БД
    python -m case_1.rag.sqlite_vec_store --query "Сколько дней отпуска?" --top-k 5

    # пересоздать БД с нуля
    python -m case_1.rag.sqlite_vec_store --dirs data/docs --rebuild
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import sqlite_vec

if __package__:
    from .config import rag_config
    from .embeddings import get_embedder
else:  # запуск напрямую: python src/case_1/rag/sqlite_vec_store.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from case_1.rag.config import rag_config
    from case_1.rag.embeddings import get_embedder

_DB_SUFFIX = ".sqlite3"
_TEXT_SUFFIXES = {".txt", ".md"}
_SQLITE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}
_SUPPORTED_SUFFIXES = _TEXT_SUFFIXES | _SQLITE_SUFFIXES | {".docx", ".json", ".csv"}
_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".mypy_cache",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "node_modules",
    "venv",
}
_INTERNAL_TABLES = {"store_meta", "indexed_files", "chunks", "vec_chunks"}


# --------------------------------------------------------------------------- #
# Вспомогательные функции
# --------------------------------------------------------------------------- #


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._-")
    return cleaned or "dir"


def database_path(directory: str | Path, db_dir: str | Path | None = None) -> Path:
    """Путь к отдельной БД для каталога ``directory``.

    Имя файла содержит читаемое имя каталога и короткий хеш абсолютного пути,
    поэтому каталоги с одинаковыми именами не перезаписывают друг друга.
    """
    root = Path(directory).expanduser().resolve()
    base = (
        Path(db_dir).expanduser().resolve()
        if db_dir is not None
        else Path(rag_config.vector_db_dir).expanduser().resolve()
    )
    digest = hashlib.sha1(str(root).encode("utf-8")).hexdigest()[:10]
    return base / f"{_slug(root.name or 'root')}-{digest}{_DB_SUFFIX}"


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _shorten(value: object, limit: int = 400) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."


def _iter_files(root: Path, skip_dir: Path | None = None) -> Iterator[Path]:
    """Рекурсивно перебрать поддерживаемые файлы, пропуская служебные каталоги."""
    root = root.resolve()
    skip = skip_dir.resolve() if skip_dir is not None else None
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        kept: list[str] = []
        for name in sorted(dirnames):
            if name in _SKIP_DIRS:
                continue
            child = current / name
            if skip is not None and child.resolve() == skip:
                continue
            kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            path = current / name
            if path.suffix.lower() in _SUPPORTED_SUFFIXES:
                yield path


def _text_chunks(text: str, chunk_size: int) -> list[str]:
    paragraphs = [part.strip() for part in text.splitlines() if part.strip()]
    chunks: list[str] = []
    current: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal current, size
        if current:
            chunks.append("\n".join(current))
            current = []
            size = 0

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            flush()
            for start in range(0, len(paragraph), chunk_size):
                chunks.append(paragraph[start : start + chunk_size])
            continue
        if current and size + len(paragraph) > chunk_size:
            flush()
        current.append(paragraph)
        size += len(paragraph) + 1
    flush()
    return chunks


def _flatten_json(value: object, prefix: str = "") -> Iterator[tuple[str, object]]:
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield from _flatten_json(child, child_prefix)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _flatten_json(child, f"{prefix}[{index}]")
    else:
        yield prefix, value


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


# --------------------------------------------------------------------------- #
# Извлечение текста из файлов
# --------------------------------------------------------------------------- #


def _load_text(path: Path, rel: str, chunk_size: int) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig", errors="ignore")
    return [
        {
            "text": chunk,
            "meta": {
                "file": rel,
                "source": path.suffix[1:].lower(),
                "chunk": number,
            },
        }
        for number, chunk in enumerate(_text_chunks(text, chunk_size), start=1)
    ]


def _load_json(path: Path, rel: str) -> list[dict]:
    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)
    return [
        {
            "text": f"{json_path} = {_shorten(value)}",
            "meta": {"file": rel, "source": "json", "path": json_path},
        }
        for json_path, value in _flatten_json(data)
    ]


def _load_csv(path: Path, rel: str) -> list[dict]:
    chunks: list[dict] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row_number, row in enumerate(reader, start=1):
            text = " | ".join(f"{key} = {_shorten(value)}" for key, value in row.items())
            chunks.append(
                {
                    "text": text,
                    "meta": {"file": rel, "source": "csv", "row": row_number},
                }
            )
    return chunks


def _load_docx(path: Path, rel: str, chunk_size: int) -> list[dict]:
    from docx import Document as DocxDocument

    document = DocxDocument(path)
    items: list[tuple[str, str]] = []
    headings: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower()
        if style.startswith(("heading", "заголовок")):
            digits = "".join(ch for ch in (paragraph.style.name or "") if ch.isdigit())
            level = int(digits) if digits else 1
            headings = headings[: level - 1] + [text]
        else:
            items.append((" > ".join(headings), text))

    chunks: list[dict] = []
    current_head: str | None = None
    current_texts: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal current_head, current_texts, size
        if not current_texts:
            return
        body = "\n".join(current_texts)
        text = f"Раздел: {current_head}\n{body}" if current_head else body
        chunks.append(
            {
                "text": text,
                "meta": {
                    "file": rel,
                    "source": "docx",
                    "section": current_head or "",
                    "chunk": len(chunks) + 1,
                },
            }
        )
        current_head = None
        current_texts = []
        size = 0

    for head, text in items:
        if current_texts and (head != current_head or size + len(text) > chunk_size):
            flush()
        if not current_texts:
            current_head = head
        current_texts.append(text)
        size += len(text) + 1
    flush()
    return chunks


def _load_sqlite(path: Path, rel: str, row_limit: int) -> list[dict]:
    chunks: list[dict] = []
    uri = f"file:{path.as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    try:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name"
            )
        ]
        for table in tables:
            if table in _INTERNAL_TABLES:
                continue
            quoted = _quote_identifier(table)
            try:
                columns = [
                    column[1]
                    for column in connection.execute(f"PRAGMA table_info({quoted})")
                ]
                count = connection.execute(
                    f"SELECT COUNT(*) FROM {quoted}"
                ).fetchone()[0]
            except sqlite3.DatabaseError:
                continue

            chunks.append(
                {
                    "text": (
                        f"Таблица {table} ({count} строк). "
                        f"Колонки: {', '.join(columns)}"
                    ),
                    "meta": {
                        "file": rel,
                        "source": "sqlite",
                        "table": table,
                        "kind": "schema",
                    },
                }
            )

            try:
                rows = connection.execute(
                    f"SELECT * FROM {quoted} LIMIT ?", (row_limit,)
                )
                for row_number, row in enumerate(rows, start=1):
                    values = " | ".join(
                        f"{column} = {_shorten(value, 200)}"
                        for column, value in zip(columns, row)
                    )
                    chunks.append(
                        {
                            "text": f"Таблица {table}: {values}",
                            "meta": {
                                "file": rel,
                                "source": "sqlite",
                                "table": table,
                                "row": row_number,
                            },
                        }
                    )
            except sqlite3.DatabaseError:
                continue
    finally:
        connection.close()
    return chunks


def _load_chunks(path: Path, rel: str) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return _load_docx(path, rel, rag_config.chunk_size)
    if suffix == ".json":
        return _load_json(path, rel)
    if suffix == ".csv":
        return _load_csv(path, rel)
    if suffix in _TEXT_SUFFIXES:
        return _load_text(path, rel, rag_config.chunk_size)
    if suffix in _SQLITE_SUFFIXES:
        return _load_sqlite(path, rel, rag_config.db_row_limit)
    return []


# --------------------------------------------------------------------------- #
# Хранилище для одного каталога
# --------------------------------------------------------------------------- #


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
    """Векторная БД SQLite-vec для одного каталога.

    ``index_directory`` наполняет БД, ``search`` / ``retrieve`` ищут top-K.
    """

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

    # -- свойства ----------------------------------------------------------- #

    @property
    def directory(self) -> str | None:
        """Абсолютный путь проиндексированного каталога (из метаданных БД)."""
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

    # -- соединение и схема ------------------------------------------------- #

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
        connection.execute(
            "CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file)"
        )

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

    # -- метаданные эмбеддера ---------------------------------------------- #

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
        self._write_meta(
            connection, local_state=json.dumps(state, ensure_ascii=False)
        )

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

    # -- индексирование ----------------------------------------------------- #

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

            # Локальный TF-IDF требует общего словаря по всему каталогу,
            # поэтому при любом изменении пересчитываем все файлы.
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
                "DELETE FROM vec_chunks WHERE rowid = ?", [(chunk_id,) for chunk_id in ids]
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

    # -- поиск -------------------------------------------------------------- #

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


# --------------------------------------------------------------------------- #
# Фасад для запросов по всем локальным БД
# --------------------------------------------------------------------------- #


class LocalVectorRAG:
    """Поиск по всем готовым векторным БД из ``VECTOR_DB_DIR``.

    Система принимает только запрос и возвращает top-K релевантных фрагментов.
    Никакие файлы во время запроса не загружаются и не индексируются.
    """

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
                embedder = self._embedder if self._embedder is not None else get_embedder()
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
        """Ключ, описание и хранилище для каждого каталога (для реестра агента)."""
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


# --------------------------------------------------------------------------- #
# Публичный API индексирования
# --------------------------------------------------------------------------- #


def index_directories(
    directories: Iterable[str | Path],
    db_dir: str | Path | None = None,
    embedder=None,
    rebuild: bool = False,
) -> dict[str, IndexStats]:
    """Проиндексировать каталоги: каждый получит отдельную БД."""
    active_embedder = embedder if embedder is not None else get_embedder()
    result: dict[str, IndexStats] = {}
    for directory in directories:
        store = SQLiteVecStore(database_path(directory, db_dir), embedder=active_embedder)
        stats = store.index_directory(directory, rebuild=rebuild)
        result[stats.directory] = stats
    return result


def _print_hits(hits: list[dict]) -> None:
    if not hits:
        print("Ничего не найдено.")
        return
    print(f"Найдено фрагментов: {len(hits)}")
    for number, hit in enumerate(hits, start=1):
        meta = hit.get("meta") or {}
        location = meta.get("file", "?")
        if meta.get("table"):
            location += f" / {meta['table']}"
        print(f"\n[{number}] score={hit['score']:.3f}  {location}")
        print(hit["text"][:500])


def main(argv: Sequence[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(
        description="Индексирование каталогов в SQLite-vec и поиск по готовым БД"
    )
    parser.add_argument(
        "--dirs",
        nargs="+",
        default=None,
        help="каталоги для индексации (у каждого будет своя векторная БД)",
    )
    parser.add_argument(
        "--db-dir",
        default=None,
        help=f"папка для векторных БД (по умолчанию {rag_config.vector_db_dir})",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="пересоздать БД и заново посчитать все эмбеддинги",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="выполнить поиск по готовым локальным БД и выйти",
    )
    parser.add_argument("--top-k", type=int, default=None, help="сколько фрагментов вернуть")
    args = parser.parse_args(argv)

    if args.query is not None:
        rag = LocalVectorRAG(db_dir=args.db_dir)
        if not rag.stores:
            print(
                f"В {rag.db_dir} нет векторных БД. Сначала выполните индексацию "
                "с параметром --dirs."
            )
            return 1
        _print_hits(rag.retrieve(args.query, args.top_k))
        return 0

    if not args.dirs:
        parser.print_help()
        return 1

    db_dir = args.db_dir or rag_config.vector_db_dir
    embedder = get_embedder()
    has_errors = False
    for directory in args.dirs:
        try:
            stats = index_directories(
                [directory], db_dir=db_dir, embedder=embedder, rebuild=args.rebuild
            )[str(Path(directory).expanduser().resolve())]
        except (OSError, ValueError, sqlite3.DatabaseError) as exc:
            has_errors = True
            print(f"[{directory}] ошибка: {exc}")
            continue
        print(f"[{directory}]")
        print(f"  БД: {stats.db_path}")
        print(
            f"  файлов: {stats.files}, проиндексировано: {stats.indexed}, "
            f"пропущено: {stats.skipped}, удалено: {stats.removed}, "
            f"фрагментов: {stats.chunks}"
        )

    print(f"\nВекторные БД сохранены в: {Path(db_dir).expanduser().resolve()}")
    return 1 if has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

import csv
import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypedDict

from .config import rag_config


class Chunk(TypedDict):
    text: str
    meta: dict[str, Any]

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


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _iter_files(root: Path, skip_dir: Path | None = None) -> Iterator[Path]:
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


def _shorten(value: object, limit: int = 400) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."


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


def _load_text(path: Path, rel: str, chunk_size: int) -> list[Chunk]:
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


def _load_json(path: Path, rel: str) -> list[Chunk]:
    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)
    return [
        {
            "text": f"{json_path} = {_shorten(value)}",
            "meta": {"file": rel, "source": "json", "path": json_path},
        }
        for json_path, value in _flatten_json(data)
    ]


def _load_csv(path: Path, rel: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row_number, row in enumerate(reader, start=1):
            text = " | ".join(
                f"{key} = {_shorten(value)}" for key, value in row.items()
            )
            chunks.append(
                {
                    "text": text,
                    "meta": {"file": rel, "source": "csv", "row": row_number},
                }
            )
    return chunks


def _load_docx(path: Path, rel: str, chunk_size: int) -> list[Chunk]:
    from docx import Document as DocxDocument

    document = DocxDocument(str(path))
    items: list[tuple[str, str]] = []
    headings: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = paragraph.style
        style_name = (style.name or "") if style is not None else ""
        if style_name.lower().startswith(("heading", "заголовок")):
            digits = "".join(ch for ch in style_name if ch.isdigit())
            level = int(digits) if digits else 1
            headings = headings[: level - 1] + [text]
        else:
            items.append((" > ".join(headings), text))

    chunks: list[Chunk] = []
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


def _load_sqlite(path: Path, rel: str, row_limit: int) -> list[Chunk]:
    chunks: list[Chunk] = []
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
                count = connection.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[
                    0
                ]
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


def _load_chunks(path: Path, rel: str) -> list[Chunk]:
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

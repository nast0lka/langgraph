import os
import re
import sqlite3

from pydantic import BaseModel

from .config import rag_config
from .embeddings import get_embedder
from .llm import get_llm
from .vector_store import VectorStore

_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex)\b",
    re.IGNORECASE,
)


class SQLResult(BaseModel):
    sql: str


def _load_schema(conn: sqlite3.Connection) -> tuple[list[str], list[str]]:
    docs: list[str] = []
    names: list[str] = []
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    for (name,) in rows:
        cols = conn.execute(f'PRAGMA table_info("{name}")').fetchall()
        try:
            count = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        except sqlite3.DatabaseError:
            count = 0
        cols_text = ", ".join(f"{c[1]} ({c[2]})" for c in cols)
        docs.append(f"Таблица {name} ({count} строк). Колонки: {cols_text}")
        names.append(name)
    return docs, names


class DBRAG:
    def __init__(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"не найдена база данных: {path}")
        self.conn = sqlite3.connect(path, check_same_thread=False)
        schema_docs, table_names = _load_schema(self.conn)
        if not schema_docs:
            raise ValueError(f"в базе {path} нет таблиц")
        self.store = VectorStore(
            schema_docs,
            [{"table": n} for n in table_names],
            get_embedder(),
        )

    def retrieve(self, query: str, k: int) -> list[dict]:
        schema_hits = self.store.search(query, min(k, 3))
        if not schema_hits:
            return []
        schema_text = "\n".join(h["text"] for h in schema_hits)
        tables = ", ".join(h["meta"]["table"] for h in schema_hits)
        sql = self._generate_sql(query, schema_text)
        if sql is None:
            return []
        try:
            cur = self.conn.execute(sql)
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(rag_config.sql_row_limit)
        except sqlite3.DatabaseError:
            return []
        if not rows:
            return []
        lines = [", ".join(f"{c}={v}" for c, v in zip(cols, row)) for row in rows]
        text = f"Таблицы: {tables}\nSQL-запрос: {sql}\nРезультаты:\n" + "\n".join(lines)
        return [
            {"text": text, "meta": {"tables": tables}, "score": schema_hits[0]["score"]}
        ]

    def _generate_sql(self, query: str, schema_text: str) -> str | None:
        prompt = (
            f"Схема базы данных SQLite:\n{schema_text}\n\n"
            f"Вопрос пользователя: {query}\n"
            "Напиши ровно один SQL-запрос, отвечающий на вопрос. "
            "Только SELECT или WITH...SELECT, без точки с запятой и без пояснений."
        )
        try:
            raw = (
                get_llm()
                .with_structured_output(SQLResult)
                .invoke([("human", prompt)])
                .sql
            )
        except (ValueError, TypeError, KeyError, IndexError, RuntimeError, AttributeError):
            return None
        sql = (raw or "").strip().rstrip(";").strip()
        if not sql or ";" in sql:
            return None
        lowered = sql.lower()
        if not lowered.startswith(("select", "with")):
            return None
        if _FORBIDDEN_SQL.search(lowered):
            return None
        return sql

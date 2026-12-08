from .config import RAGConfig, rag_config
from .embeddings import LocalTFIDFEmbedder, get_embedder

__all__ = [
    "IndexStats",
    "LocalTFIDFEmbedder",
    "LocalVectorRAG",
    "RAGConfig",
    "SQLiteVecStore",
    "database_path",
    "get_embedder",
    "index_directories",
    "rag_config",
]

_SQLITE_EXPORTS = {
    "IndexStats",
    "LocalVectorRAG",
    "SQLiteVecStore",
    "database_path",
    "index_directories",
}


def __getattr__(name: str):
    """Ленивый импорт хранилища.

    Это позволяет запускать ``python -m case_1.rag.sqlite_vec_store`` без
    предварительного импорта того же модуля пакетом (иначе появляется
    предупреждение runpy).
    """
    if name in _SQLITE_EXPORTS:
        from . import sqlite_vec_store

        return getattr(sqlite_vec_store, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

from case_1.rag import LocalVectorRAG


def build_registry():
    """Собрать источники из готовых локальных векторных БД.

    Один каталог, проиндексированный в отдельную БД, становится отдельным
    источником для саб-агента. Никакие файлы при старте не загружаются.
    """
    rag = LocalVectorRAG()
    if not rag.stores:
        raise FileNotFoundError(
            f"Не найдены локальные векторные БД в {rag.db_dir}. "
            "Сначала проиндексируйте каталоги:\n"
            "  python -m case_1.rag.sqlite_vec_store "
            "--dirs data/docs data/json data/db"
        )

    return {
        key: (description, store)
        for key, description, store in rag.iter_sources()
    }

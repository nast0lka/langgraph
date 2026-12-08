import argparse
import sqlite3
import sys
from pathlib import Path
from typing import Sequence

if __package__:
    from .config import rag_config
    from .embeddings import get_embedder
    from .local_rag import LocalVectorRAG
    from .vector_store import (
        IndexStats,
        SQLiteVecStore,
        database_path,
        index_directories,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from case_1.rag.config import rag_config
    from case_1.rag.embeddings import get_embedder
    from case_1.rag.local_rag import LocalVectorRAG
    from case_1.rag.vector_store import (
        IndexStats,
        SQLiteVecStore,
        database_path,
        index_directories,
    )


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
    parser.add_argument(
        "--top-k", type=int, default=None, help="сколько фрагментов вернуть"
    )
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

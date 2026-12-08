import os

from case_1.rag.db_rag import DBRAG
from case_1.rag.docx_rag import DocxRAG
from case_1.rag.json_rag import JsonRAG

from .config import agent_config


def build_registry():
    docx_path = os.path.join(agent_config.data_dir, agent_config.docx_file)
    json_path = os.path.join(agent_config.data_dir, agent_config.json_file)
    db_path = os.path.join(agent_config.data_dir, agent_config.db_file)

    missing = [p for p in (docx_path, json_path, db_path) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Отсутствуют файлы данных: "
            + ", ".join(missing)
            + ". Создайте их командой: py main.py --seed"
        )

    return {
        "docx": ("Word-документ (политика компании)", DocxRAG(docx_path)),
        "json": (
            "JSON-файл (структурированные данные о сотрудниках)",
            JsonRAG(json_path),
        ),
        "db": ("База данных SQLite (таблицы сотрудников и отделов)", DBRAG(db_path)),
    }

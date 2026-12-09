import os
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from case_1.rag import LocalVectorRAG, SQLiteVecStore

SourceEntry = tuple[str, SQLiteVecStore]
Registry = dict[str, SourceEntry]

load_dotenv()



@dataclass
class AgentConfig:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_base_url: str | None = os.getenv("LLM_BASE_URL") or None
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0"))

    data_dir: str = os.getenv("DATA_DIR", "data")
    docx_file: str = os.getenv("DOCX_FILE", "docs/policy.docx")
    json_file: str = os.getenv("JSON_FILE", "json/employees.json")
    db_file: str = os.getenv("DB_FILE", "db/company.db")

    recursion_limit: int = int(os.getenv("RECURSION_LIMIT", "40"))


agent_config = AgentConfig()


def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=agent_config.llm_model,
        api_key=agent_config.openai_api_key,  # pyright: ignore[reportArgumentType]
        base_url=agent_config.llm_base_url,
        temperature=agent_config.llm_temperature,
    )


def build_registry() -> Registry:
    """Собрать источники из готовых локальных векторных БД."""
    rag = LocalVectorRAG()
    if not rag.stores:
        raise FileNotFoundError(
            f"Не найдены локальные векторные БД в {rag.db_dir}."
            "Сначала проиндексируйте каталоги:\n"
            "  python -m case_1.rag.sqlite_vec_store "
            "--dirs data/docs data/json data/db"
        )

    return {key: (description, store) for key, description, store in rag.iter_sources()}

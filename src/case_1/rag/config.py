import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass
class RAGConfig:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_base_url: str | None = os.getenv("LLM_BASE_URL") or None
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0"))

    embed_provider: str = os.getenv("EMBED_PROVIDER", "openai")
    embed_model: str = os.getenv("EMBED_MODEL", "text-embedding-3-small")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    sql_row_limit: int = int(os.getenv("SQL_ROW_LIMIT", "20"))


rag_config = RAGConfig()

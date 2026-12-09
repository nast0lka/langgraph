import os
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()


@dataclass
class RAGConfig:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")

    embed_model: str = os.getenv("EMBED_MODEL", "text-embedding-3-small")
    embed_batch_size: int = int(os.getenv("EMBED_BATCH_SIZE", "64"))

    vector_db_dir: str = os.getenv("VECTOR_DB_DIR", "data/vector_db")
    min_score: float = float(os.getenv("MIN_SCORE", "0.05"))

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    db_row_limit: int = int(os.getenv("DB_ROW_LIMIT", "1000"))
    top_k: int = int(os.getenv("TOP_K", "5"))


rag_config = RAGConfig()


def get_embedder():
    return OpenAIEmbeddings(
        model=rag_config.embed_model,
        api_key=rag_config.openai_api_key,  # pyright: ignore[reportArgumentType]
    )

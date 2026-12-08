from functools import lru_cache

from langchain_openai import ChatOpenAI

from .config import rag_config


@lru_cache
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=rag_config.llm_model,
        api_key=rag_config.openai_api_key,
        base_url=rag_config.llm_base_url,
        temperature=rag_config.llm_temperature,
    )

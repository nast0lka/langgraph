

from enum import Enum

from pydantic import BaseModel, Field


class Verdict(str, Enum):
    ANSWERS = "answers"      # есть прямой ответ
    PARTIAL = "partial"      # есть часть ответа или косвенные данные
    NONE = "none"            # источник изучен, ответа нет
    UNCERTAIN = "uncertain"  # определить не удалось

class Evidence(BaseModel):
    chunk_ref: int = Field(description="номер фрагмента из выдачи, [1], [2]...")
    quote: str = Field(max_length=400, description="дословная цитата из фрагмента")


class RefinedQuery(BaseModel):
    query: str = Field(description="Переформулированный поисковый запрос")


class SubAgentExtract(BaseModel):
    evidence: list[Evidence] = Field(default_factory=list)
    verdict: Verdict
    summary: str = Field(default="", description="1-3 предложения, ТОЛЬКО на основе evidence")
    missing: str | None = Field(
        default=None, description="чего не хватает для полного ответа"
    )


class Synthesis(BaseModel):
    answer: str = Field(description="итоговый ответ пользователю")
    contradictions: list[str] = Field(
        default_factory=list,
        description="список противоречий между источниками, каждое с указанием источников",
    )

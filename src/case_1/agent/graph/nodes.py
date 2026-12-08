from langgraph.types import Send
from pydantic import BaseModel, Field

from case_1.rag.config import rag_config

from ..config import agent_config, get_llm

_RAG_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    RuntimeError,
    AttributeError,
    OSError,
)


class RefinedQuery(BaseModel):
    query: str = Field(description="Переформулированный поисковый запрос")


class SubAgentExtract(BaseModel):
    relevant: bool = Field(
        description="есть ли в документах информация, относящаяся к запросу"
    )
    extract: str = Field(
        description="выдержка, содержащая только релевантные запросу факты"
    )
    confidence: float = Field(
        default=0.5, ge=0.0, le=1.0, description="уверенность в релевантности"
    )


class Synthesis(BaseModel):
    answer: str = Field(description="итоговый ответ пользователю")
    contradictions: list[str] = Field(
        default_factory=list,
        description="список противоречий между источниками, каждое с указанием источников",
    )


REFINE_SYSTEM = (
    "Ты корректируешь поисковые запросы перед поиском в корпоративной базе знаний. "
    "Твоя задача — сделать запрос максимально точным для семантического поиска: "
    "убери разговорные обороты, добавь ключевые термины и синонимы, "
    "сохрани язык оригинала. Не отвечай на запрос, только переформулируй его."
)

SUBAGENT_SYSTEM = (
    "Ты поисковый агент, работающий строго по одному источнику информации. "
    "Отвечай только на основе предоставленных документов. "
    "Извлекай только факты, относящиеся к запросу, с указанием раздела, пути или таблицы. "
    "Не выдумывай и не добавляй внешние знания. "
    "Если в документах нет ничего релевантного — relevant=false."
)

SYNTHESIS_SYSTEM = (
    "Ты аналитик, сводящий выдержки из нескольких источников информации в итоговый ответ. "
    "Отвечай на языке запроса пользователя. "
    "КРИТИЧЕСКИ ВАЖНО: если выдержки из разных источников противоречат друг другу "
    "(разные числа, даты, факты), НЕ выбирай произвольную версию — "
    "обязательно сообщи пользователю о противоречии, приведя оба варианта с указанием источников. "
    "Поле contradictions заполняй только реально обнаруженными противоречиями."
)


def refine_query(state: dict) -> dict:
    llm = get_llm()
    user_query = state["user_query"]
    history = state.get("query_history") or []
    feedback = state.get("retry_feedback") or ""
    attempts = state.get("refine_attempts", 0) + 1
    update = {"refine_attempts": attempts, "pending_results": None}

    if attempts > agent_config.max_refine_attempts:
        update["refined_query"] = state.get("refined_query") or user_query
        update["retry_feedback"] = ""
        return update

    prompt = f"Исходный запрос пользователя: {user_query}"
    if feedback:
        prompt += (
            f"\n\nПредыдущая попытка поиска не дала результатов. Причина: {feedback}"
            "\nСформулируй запрос иначе: используй другие термины и синонимы."
        )
    if history:
        prompt += "\n\nПредыдущие формулировки (не повторяй их): " + "; ".join(history)

    try:
        refined = (
            llm.with_structured_output(RefinedQuery)
            .invoke([("system", REFINE_SYSTEM), ("human", prompt)])
            .query.strip()
        )
    except _RAG_ERRORS:
        refined = ""
    if not refined or refined in history:
        refined = user_query

    update["refined_query"] = refined
    update["query_history"] = [refined]
    update["retry_feedback"] = ""
    return update


def make_route_to_subagents(sources: list[str]):
    def route(state: dict) -> list[Send]:
        query = state.get("refined_query") or state["user_query"]
        return [
            Send(
                "rag_subagent",
                {
                    "source": source,
                    "query": query,
                    "user_query": state["user_query"],
                },
            )
            for source in sources
        ]

    return route


def make_subagent(registry: dict):
    def rag_subagent(state: dict) -> dict:
        source = state["source"]
        query = state["query"]
        user_query = state.get("user_query") or query
        source_desc, rag = registry[source]

        result = {
            "source": source,
            "source_desc": source_desc,
            "extract": None,
            "confidence": 0.0,
            "note": "",
        }
        try:
            docs = rag.retrieve(query, rag_config.top_k)
        except _RAG_ERRORS as exc:
            docs = []
            result["note"] = f"ошибка поиска: {exc}"

        if not docs:
            if not result["note"]:
                result["note"] = "ничего не найдено"
            return {"pending_results": [result]}

        context = "\n\n".join(
            f"[Фрагмент {i + 1}]\n{doc['text']}" for i, doc in enumerate(docs)
        )
        prompt = (
            f"Источник: {source_desc}\n"
            f"Исходный запрос пользователя: {user_query}\n"
            f"Термины для поиска (подсказки): {query}\n\n"
            f"Найденные документы:\n{context}\n\n"
            "Извлеки выдержку с фактами, релевантными исходному запросу пользователя."
        )
        try:
            answer = (
                get_llm()
                .with_structured_output(SubAgentExtract)
                .invoke([("system", SUBAGENT_SYSTEM), ("human", prompt)])
            )
            if answer.relevant and answer.extract.strip():
                result["extract"] = answer.extract.strip()
                result["confidence"] = float(answer.confidence)
            else:
                result["note"] = "релевантных фактов нет"
        except _RAG_ERRORS as exc:
            result["note"] = f"ошибка извлечения: {exc}"

        return {"pending_results": [result]}

    return rag_subagent


def synthesize(state: dict) -> dict:
    results = state.get("pending_results") or []
    usable = [r for r in results if r.get("extract")]

    if not usable:
        attempts = state.get("refine_attempts", 0)
        if attempts >= agent_config.max_refine_attempts:
            return {
                "final_answer": "В доступных источниках не найдено информации по запросу.",
                "contradictions": [],
                "retry_feedback": "",
            }
        return {
            "retry_feedback": "поиск не вернул ни одного релевантного фрагмента",
            "final_answer": "",
            "contradictions": [],
        }

    parts = "\n\n".join(
        f"### Источник: {r['source_desc']}\n{r['extract']}" for r in usable
    )
    prompt = (
        f"Вопрос пользователя: {state['user_query']}\n\n"
        f"Выдержки из источников:\n{parts}\n\n"
        "Составь итоговый ответ на вопрос, опираясь только на выдержки."
    )
    try:
        synthesis = (
            get_llm()
            .with_structured_output(Synthesis)
            .invoke([("system", SYNTHESIS_SYSTEM), ("human", prompt)])
        )
        return {
            "final_answer": synthesis.answer,
            "contradictions": synthesis.contradictions,
            "retry_feedback": "",
        }
    except _RAG_ERRORS:
        return {
            "final_answer": parts,
            "contradictions": [],
            "retry_feedback": "",
        }


def route_after_synthesis(state: dict) -> str:
    if state.get("retry_feedback"):
        return "refine_query"
    return "__end__"

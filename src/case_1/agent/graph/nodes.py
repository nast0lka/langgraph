from typing import Any, cast

from langgraph.types import Send

from case_1.rag.config import rag_config

from ..config import Registry, get_llm
from ..models import RefinedQuery, SubAgentExtract, Synthesis, Verdict
from ..prompt import REFINE_SYSTEM, SUBAGENT_SYSTEM, SYNTHESIS_SYSTEM
from .state import AgentState, SubAgentResult

_RAG_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    RuntimeError,
    AttributeError,
    OSError,
)

_VERDICT_CONFIDENCE = {
    Verdict.ANSWERS: 1.0,
    Verdict.PARTIAL: 0.6,
    Verdict.NONE: 0.0,
    Verdict.UNCERTAIN: 0.3,
}


def _format_extract(answer: SubAgentExtract) -> str:
    text = " ".join(f"[{ev.chunk_ref}] {ev.quote}" for ev in answer.evidence)
    if answer.summary:
        text += f"\nКратко: {answer.summary}"
    if answer.missing:
        text += f"\nЧего не хватает: {answer.missing}"
    return text


def refine_query(state: AgentState) -> dict[str, Any]:
    llm = get_llm()
    user_query = state["user_query"]
    prompt = f"Исходный запрос пользователя: {user_query}"
    try:
        refined = (
            cast(
                RefinedQuery,
                llm.with_structured_output(RefinedQuery).invoke(
                    [("system", REFINE_SYSTEM), ("human", prompt)]
                ),
            )
            .query.strip()
        )
    except _RAG_ERRORS:
        refined = ""
    if not refined:
        refined = user_query
    return {"refined_query": refined}


def make_route_to_subagents(sources: list[str]):
    def route(state: AgentState) -> list[Send]:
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


def make_subagent(registry: Registry):
    def rag_subagent(state: AgentState) -> dict[str, Any]:
        source = state.get("source", "")
        query = state.get("query", "")
        user_query = state.get("user_query", "") or query
        source_desc, rag = registry[source]

        result: SubAgentResult = {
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
            answer = cast(
                SubAgentExtract,
                get_llm()
                .with_structured_output(SubAgentExtract)
                .invoke([("system", SUBAGENT_SYSTEM), ("human", prompt)]),
            )
            if answer.verdict in (Verdict.ANSWERS, Verdict.PARTIAL) and answer.evidence:
                result["extract"] = _format_extract(answer)
                result["confidence"] = _VERDICT_CONFIDENCE[answer.verdict]
            else:
                note = f"релевантных фактов нет (verdict={answer.verdict.value})"
                if answer.missing:
                    note += f"; {answer.missing}"
                result["note"] = note
        except _RAG_ERRORS as exc:
            result["note"] = f"ошибка извлечения: {exc}"

        return {"pending_results": [result]}

    return rag_subagent


def synthesize(state: AgentState) -> dict[str, Any]:
    results = state.get("pending_results") or []
    usable = [r for r in results if r.get("extract")]

    if not usable:
        return {
            "final_answer": "В доступных источниках не найдено информации по запросу.",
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
        synthesis = cast(
            Synthesis,
            get_llm()
            .with_structured_output(Synthesis)
            .invoke([("system", SYNTHESIS_SYSTEM), ("human", prompt)]),
        )
        return {
            "final_answer": synthesis.answer,
            "contradictions": synthesis.contradictions,
        }
    except _RAG_ERRORS:
        return {
            "final_answer": parts,
            "contradictions": [],
        }

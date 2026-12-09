from typing import Any, cast

from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.types import Send

from case_1.rag import LocalVectorRAG, resolve_db
from case_1.rag.config import rag_config
from case_1.rag.local_rag import format_hits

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


@tool
def search_source(query: str, db_name: str) -> str:
    """Семантический поиск по конкретной векторной БД. Возвращает релевантные фрагменты."""
    rag = LocalVectorRAG()
    hits = rag.retrieve(query, rag_config.top_k, db_path=resolve_db(db_name))
    return format_hits(hits) if hits else "По запросу ничего не найдено."


agent1 = create_agent(
    model=get_llm(),   # свой параметр на каждого агента
    tools=[search_source],
    system_prompt=SUBAGENT_SYSTEM,
    response_format=SubAgentExtract,
)

agent2 = create_agent(
    model=get_llm(),   # свой параметр на каждого агента
    tools=[search_source],
    system_prompt=SUBAGENT_SYSTEM,
    response_format=SubAgentExtract,
)

agent3 = create_agent(
    model=get_llm(),   # свой параметр на каждого агента
    tools=[search_source],
    system_prompt=SUBAGENT_SYSTEM,
    response_format=SubAgentExtract,
)

AGENT_DEFS: list[tuple[str, str, object]] = [
    ("agent1", "docs", agent1),
    ("agent2", "json", agent2),
    ("agent3", "db", agent3),
]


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


def make_route_to_agents():
    def route(state: AgentState) -> list[Send]:
        query = state.get("refined_query") or state["user_query"]
        return [
            Send(name, {"query": query, "user_query": state["user_query"]})
            for name, _, _ in AGENT_DEFS
        ]

    return route


def make_agent_node(agent, source: str, registry: Registry):
    def agent_node(state: AgentState) -> dict[str, Any]:
        user_query = state.get("user_query", "")
        query = state.get("query", "") or state.get("refined_query") or user_query
        source_desc, _ = registry[source]

        result: SubAgentResult = {
            "source": source,
            "source_desc": source_desc,
            "answer": None,
            "note": "",
        }
        try:
            out = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Источник: {source_desc}\n"
                                f"Исходный запрос пользователя: {user_query}\n"
                                f"Термины для поиска (подсказки): {query}\n\n"
                                f"Ищи данные только в векторной БД '{source}': "
                                "вызывай search_source с db_name='<имя БД>'. "
                                "Можно несколько запросов, но не более 3."
                            ),
                        }
                    ]
                },
                config={"recursion_limit": 15},
            )
            answer = out.get("structured_response")
            if answer is not None:
                result["answer"] = cast(SubAgentExtract, answer)
                if (
                    result["answer"].verdict not in (Verdict.ANSWERS, Verdict.PARTIAL)
                    or not result["answer"].evidence
                ):
                    note = (
                        "релевантных фактов нет "
                        f"(verdict={result['answer'].verdict.value})"
                    )
                    if result["answer"].missing:
                        note += f"; {result['answer'].missing}"
                    result["note"] = note
        except GraphRecursionError:
            result["note"] = "лимит шагов поиска исчерпан"
        except _RAG_ERRORS as exc:
            result["note"] = f"ошибка поиска: {exc}"

        return {"pending_results": [result]}

    return agent_node


def synthesize(state: AgentState) -> dict[str, Any]:
    results = state.get("pending_results") or []
    usable: list[tuple[str, SubAgentExtract]] = []
    for r in results:
        answer = r.get("answer")
        if (
            answer is not None
            and answer.verdict in (Verdict.ANSWERS, Verdict.PARTIAL)
            and answer.evidence
        ):
            usable.append((r["source_desc"], answer))

    if not usable:
        return {
            "final_answer": "В доступных источниках не найдено информации по запросу.",
            "contradictions": [],
        }

    parts = "\n\n".join(
        f"### Источник: {source_desc}\n{_format_extract(answer)}"
        for source_desc, answer in usable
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

from collections.abc import Callable
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError

from .config import AgentConfig, Registry, agent_config, build_registry
from .graph.builder import build_graph
from .graph.state import AgentState


class QueryOutcome(TypedDict):
    refined_query: str
    final_answer: str
    contradictions: list[str]
    subagents: list[dict[str, Any]]


class Agent:
    """Высокоуровневый интерфейс мультиагентной RAG-системы.

    Собирает реестр RAG-источников (модуль rag) и граф агента один раз,
    затем отвечает на произвольное число запросов.
    """

    def __init__(self, registry: Registry | None = None, config: AgentConfig | None = None):
        self.config = config or agent_config
        self.registry = registry if registry is not None else build_registry()
        self.graph = build_graph(self.registry)

    def query(
        self,
        text: str,
        on_update: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> QueryOutcome:
        """Прогнать один запрос через граф и вернуть итоговый результат.

        Возвращает QueryOutcome: refined_query, final_answer, contradictions,
        subagents (список выжимок каждого источника).
        """
        init: AgentState = {
            "user_query": text,
            "refined_query": "",
            "pending_results": [],
            "contradictions": [],
        }
        run_config: RunnableConfig = {"recursion_limit": self.config.recursion_limit}
        outcome: QueryOutcome = {
            "refined_query": "",
            "final_answer": "",
            "contradictions": [],
            "subagents": [],
        }
        try:
            for update in self.graph.stream(init, run_config, stream_mode="updates"):
                for node, payload in update.items():
                    if not isinstance(payload, dict):
                        continue
                    if on_update is not None:
                        on_update(node, payload)
                    if node == "refine_query":
                        outcome["refined_query"] = payload.get("refined_query", "")
                    elif node == "rag_subagent":
                        for r in payload.get("pending_results") or []:
                            outcome["subagents"].append(dict(r))
                    elif node == "synthesize":
                        outcome["final_answer"] = payload.get("final_answer", "")
                        outcome["contradictions"] = list(
                            payload.get("contradictions") or []
                        )
        except GraphRecursionError:
            outcome["final_answer"] = (
                "Достигнут лимит итераций графа — выполнение остановлено "
                "во избежание зацикливания."
            )
        return outcome


__all__ = [
    "Agent",
    "AgentConfig",
    "AgentState",
    "agent_config",
    "build_graph",
    "build_registry",
]

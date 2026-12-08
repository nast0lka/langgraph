from langgraph.errors import GraphRecursionError

from .config import AgentConfig, agent_config
from .graph.builder import build_graph
from .graph.state import AgentState
from .registry import build_registry


class Agent:
    """Высокоуровневый интерфейс мультиагентной RAG-системы.

    Собирает реестр RAG-источников (модуль rag) и граф агента один раз,
    затем отвечает на произвольное число запросов.
    """

    def __init__(self, registry: dict | None = None, config: AgentConfig | None = None):
        self.config = config or agent_config
        self.registry = registry if registry is not None else build_registry()
        self.graph = build_graph(self.registry)

    def query(self, text: str, on_update=None) -> dict:
        """Прогнать один запрос через граф и вернуть итоговый результат.

        Возвращает dict с ключами: refined_query, final_answer, contradictions,
        subagents (список выжимок каждого источника).
        """
        init: AgentState = {
            "user_query": text,
            "refined_query": "",
            "query_history": [],
            "refine_attempts": 0,
            "pending_results": [],
            "contradictions": [],
            "retry_feedback": "",
        }
        config = {"recursion_limit": self.config.recursion_limit}
        outcome: dict = {
            "refined_query": "",
            "final_answer": "",
            "contradictions": [],
            "subagents": [],
        }
        try:
            for update in self.graph.stream(init, config, stream_mode="updates"):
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
                        if payload.get("retry_feedback"):
                            continue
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

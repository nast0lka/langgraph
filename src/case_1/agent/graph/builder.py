from langgraph.graph import END, START, StateGraph

from ..config import Registry
from .nodes import (
    make_route_to_subagents,
    make_subagent,
    refine_query,
    synthesize,
)
from .state import AgentState


def build_graph(registry: Registry):
    graph = StateGraph(AgentState)
    _ = graph.add_node("refine_query", refine_query)
    _ = graph.add_node("rag_subagent", make_subagent(registry))
    _ = graph.add_node("synthesize", synthesize)

    _ = graph.add_edge(START, "refine_query")
    _ = graph.add_conditional_edges(
        "refine_query",
        make_route_to_subagents(list(registry.keys())),
        ["rag_subagent"],
    )
    _ = graph.add_edge("rag_subagent", "synthesize")
    _ = graph.add_edge("synthesize", END)
    return graph.compile()

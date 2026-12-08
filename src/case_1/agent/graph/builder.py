from langgraph.graph import END, START, StateGraph

from .nodes import (
    make_route_to_subagents,
    make_subagent,
    refine_query,
    route_after_synthesis,
    synthesize,
)
from .state import AgentState


def build_graph(registry: dict):
    graph = StateGraph(AgentState)
    graph.add_node("refine_query", refine_query)
    graph.add_node("rag_subagent", make_subagent(registry))
    graph.add_node("synthesize", synthesize)

    graph.add_edge(START, "refine_query")
    graph.add_conditional_edges(
        "refine_query",
        make_route_to_subagents(list(registry.keys())),
        ["rag_subagent"],
    )
    graph.add_edge("rag_subagent", "synthesize")
    graph.add_conditional_edges(
        "synthesize",
        route_after_synthesis,
        {"refine_query": "refine_query", "__end__": END},
    )
    return graph.compile()

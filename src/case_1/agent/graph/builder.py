from langgraph.graph import END, START, StateGraph

from ..config import Registry
from .nodes import (
    AGENT_DEFS,
    make_agent_node,
    make_route_to_agents,
    refine_query,
    synthesize,
)
from .state import AgentState


def build_graph(registry: Registry):
    graph = StateGraph(AgentState)
    _ = graph.add_node("refine_query", refine_query)  # pyright: ignore[reportUnknownMemberType]
    for name, source, agent in AGENT_DEFS:
        _ = graph.add_node(  # pyright: ignore[reportUnknownMemberType]
            name, make_agent_node(agent, source, registry)
        )
    _ = graph.add_node("synthesize", synthesize)  # pyright: ignore[reportUnknownMemberType]

    _ = graph.add_edge(START, "refine_query")
    _ = graph.add_conditional_edges(
        "refine_query",
        make_route_to_agents(),
        [name for name, _, _ in AGENT_DEFS],
    )
    for name, _, _ in AGENT_DEFS:
        _ = graph.add_edge(name, "synthesize")
    _ = graph.add_edge("synthesize", END)
    return graph.compile()  # pyright: ignore[reportUnknownMemberType]
import operator
from typing import Annotated, TypedDict


def reduce_results(new: list | None, old: list | None) -> list:
    if new is None:
        return []
    return (old or []) + (new or [])


class AgentState(TypedDict, total=False):
    user_query: str
    refined_query: str
    retry_feedback: str
    query_history: Annotated[list[str], operator.add]
    refine_attempts: int
    pending_results: Annotated[list[dict], reduce_results]
    final_answer: str
    contradictions: Annotated[list[str], operator.add]

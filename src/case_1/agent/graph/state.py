import operator
from typing import Annotated, NotRequired, TypedDict

from ..models import SubAgentExtract


def reduce_results(new: list | None, old: list | None) -> list:
    if new is None:
        return []
    return (old or []) + (new or [])


class SubAgentResult(TypedDict):
    source: str
    source_desc: str
    answer: SubAgentExtract | None
    note: str


class AgentState(TypedDict):
    user_query: str
    refined_query: str #уточнённая формулировка с добавленными терминами и синонимами
    pending_results: Annotated[list[SubAgentResult], reduce_results] #список SubAgentResult
    contradictions: Annotated[list[str], operator.add] #список строк с найденными противоречиями между источниками.
    final_answer: NotRequired[str]
    source: NotRequired[str] #источник, адресуемый саб-агенту через Send
    query: NotRequired[str] #поисковый запрос для саб-агента (уточнённый, с терминами)

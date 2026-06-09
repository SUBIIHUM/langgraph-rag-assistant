from typing import Any, TypedDict


class AgentState(TypedDict):
    query: str
    answer: str
    route: str
    context: str
    sources: list[dict[str, Any]]
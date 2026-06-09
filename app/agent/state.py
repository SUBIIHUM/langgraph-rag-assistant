from typing import TypedDict


class AgentState(TypedDict):
    query: str
    answer: str
    route: str
    context: str
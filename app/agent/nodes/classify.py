from typing import Literal

from app.agent.state import AgentState


async def classify_query(state: AgentState) -> dict[str, str]:
    query = state["query"].lower()

    document_keywords = {
        "document",
        "file",
        "pdf",
        "report",
        "policy",
        "instruction",
        "документ",
        "файл",
        "отчёт",
        "отчет",
        "инструкция",
        "регламент",
    }

    route = (
        "document"
        if any(keyword in query for keyword in document_keywords)
        else "general"
    )

    return {"route": route}


def route_query(
    state: AgentState,
) -> Literal["retrieve_documents", "generate_general_answer"]:
    if state["route"] == "document":
        return "retrieve_documents"

    return "generate_general_answer"
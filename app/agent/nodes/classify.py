from app.agent.state import AgentState

async def classify_query(state: AgentState) -> dict[str, str]:
    query = state["query"].lower()

    document_keywords = {
        "document",
        "file",
        "pdf",
        "report",
        "документ",
        "файл",
        "отчёт",
        "отчет",
    }

    route = (
        "document"
        if any(keyword in query for keyword in document_keywords)
        else "general"
    )

    return {"route": route}
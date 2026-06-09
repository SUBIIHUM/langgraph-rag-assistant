from app.agent.state import AgentState


async def retrieve_documents(state: AgentState) -> dict[str, str]:
    query = state["query"]

    context = (
        "Document retrieval has been triggered for the query: "
        f"{query}. "
        "A vector database will be connected in the next development stage."
    )

    return {"context": context}
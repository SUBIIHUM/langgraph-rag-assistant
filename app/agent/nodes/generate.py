from app.agent.state import AgentState


async def generate_answer(state: AgentState) -> dict[str, str]:
    if state["route"] == "document":
        answer = (
            "This query requires document retrieval. "
            "The retrieval tool will be added in the next stage."
        )
    else:
        answer = f"Your question was received: {state['query']}"

    return {"answer": answer}
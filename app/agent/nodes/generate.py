from app.agent.state import AgentState


async def generate_general_answer(
    state: AgentState,
) -> dict[str, str]:
    answer = f"General route selected. Your question: {state['query']}"

    return {"answer": answer}


async def generate_rag_answer(
    state: AgentState,
) -> dict[str, str]:
    context = state.get("context", "")

    if not context:
        return {
            "answer": (
                "The document route was selected, "
                "but no document context was retrieved."
            )
        }

    answer = (
        "Document route selected. "
        f"Retrieved context: {context}"
    )

    return {"answer": answer}
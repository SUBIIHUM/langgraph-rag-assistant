import pytest

from app.agent.nodes.generate import generate_rag_answer


@pytest.mark.asyncio
async def test_rag_generation_refuses_without_context() -> None:
    result = await generate_rag_answer(
        {
            "query": "What is the result?",
            "answer": "",
            "route": "document",
            "route_reason": "",
            "context": "",
            "sources": [],
            "grounded": False,
            "retrieval_status": "no_relevant_context",
        }
    )

    assert result["grounded"] is False
    assert "could not find sufficiently relevant information" in (
        result["answer"]
    )
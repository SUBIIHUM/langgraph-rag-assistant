from typing import Any

import pytest

from app.agent.nodes import retrieve


@pytest.mark.asyncio
async def test_retrieve_returns_grounded_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_search_documents(
        query: str,
    ) -> list[dict[str, Any]]:
        return [
            {
                "content": "Monte Carlo simulation is accelerated with CUDA.",
                "filename": "dissertation.pdf",
                "chunk_id": "chunk-1",
                "chunk_index": 10,
                "page": 19,
                "score": 0.82,
            }
        ]

    monkeypatch.setattr(
        retrieve,
        "search_documents",
        fake_search_documents,
    )

    result = await retrieve.retrieve_documents(
        {
            "query": "What method is used?",
            "answer": "",
            "route": "document",
            "route_reason": "",
            "context": "",
            "sources": [],
            "grounded": False,
            "retrieval_status": "",
        }
    )

    assert result["grounded"] is True
    assert result["retrieval_status"] == "relevant_context_found"
    assert len(result["sources"]) == 1
    assert result["sources"][0]["page"] == 19


@pytest.mark.asyncio
async def test_retrieve_returns_no_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_search_documents(
        query: str,
    ) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(
        retrieve,
        "search_documents",
        fake_search_documents,
    )

    result = await retrieve.retrieve_documents(
        {
            "query": "Unknown question",
            "answer": "",
            "route": "document",
            "route_reason": "",
            "context": "",
            "sources": [],
            "grounded": False,
            "retrieval_status": "",
        }
    )

    assert result["grounded"] is False
    assert result["sources"] == []
    assert result["retrieval_status"] == "no_relevant_context"

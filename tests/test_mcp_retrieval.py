from typing import Any

import pytest

from app.agent.nodes import retrieve


@pytest.mark.asyncio
async def test_retrieve_uses_mcp_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSettings:
        mcp_enabled = True

    async def fake_search_documents_via_mcp(
        query: str,
    ) -> list[dict[str, Any]]:
        return [
            {
                "content": "Employees may work remotely up to two days.",
                "filename": "company_policy.txt",
                "chunk_id": "chunk-1",
                "chunk_index": 0,
                "page": None,
                "score": 0.82,
            }
        ]

    monkeypatch.setattr(
        retrieve,
        "get_settings",
        lambda: FakeSettings(),
    )
    monkeypatch.setattr(
        retrieve,
        "search_documents_via_mcp",
        fake_search_documents_via_mcp,
    )

    result = await retrieve.retrieve_documents(
        {
            "query": "How many remote work days are allowed?",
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
    assert result["retrieval_status"] == "relevant_context_found_via_mcp"
    assert result["sources"][0]["filename"] == "company_policy.txt"

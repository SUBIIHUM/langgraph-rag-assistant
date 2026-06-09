from typing import Any

import pytest

from app.agent.nodes import classify


class FakeDecision:
    def __init__(self, route: str, reason: str) -> None:
        self.route = route
        self.reason = reason


class FakeStructuredRouter:
    def __init__(self, decision: FakeDecision) -> None:
        self._decision = decision

    async def ainvoke(self, messages: list[Any]) -> FakeDecision:
        return self._decision


@pytest.mark.asyncio
async def test_classify_document_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_router = FakeStructuredRouter(
        FakeDecision(
            route="document",
            reason="The question refers to a dissertation.",
        )
    )

    monkeypatch.setattr(
        classify,
        "structured_router",
        fake_router,
    )

    result = await classify.classify_query(
        {
            "query": "What method is used in the dissertation?",
            "answer": "",
            "route": "",
            "route_reason": "",
            "context": "",
            "sources": [],
            "grounded": False,
            "retrieval_status": "",
        }
    )

    assert result["route"] == "document"
    assert "dissertation" in result["route_reason"]


@pytest.mark.asyncio
async def test_classify_general_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_router = FakeStructuredRouter(
        FakeDecision(
            route="general",
            reason="This is a general knowledge question.",
        )
    )

    monkeypatch.setattr(
        classify,
        "structured_router",
        fake_router,
    )

    result = await classify.classify_query(
        {
            "query": "What is the capital of Japan?",
            "answer": "",
            "route": "",
            "route_reason": "",
            "context": "",
            "sources": [],
            "grounded": False,
            "retrieval_status": "",
        }
    )

    assert result["route"] == "general"

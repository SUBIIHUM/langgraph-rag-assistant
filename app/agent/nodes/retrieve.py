from typing import Any

from app.agent.state import AgentState
from app.retrieval.service import (
    format_context,
    search_documents,
)


async def retrieve_documents(
    state: AgentState,
) -> dict[str, Any]:
    chunks = await search_documents(state["query"])

    if not chunks:
        return {
            "context": "",
            "sources": [],
            "grounded": False,
            "retrieval_status": "no_relevant_context",
        }

    sources = [
        {
            "filename": chunk["filename"],
            "chunk_id": chunk.get("chunk_id"),
            "chunk_index": chunk.get("chunk_index"),
            "page": chunk.get("page"),
            "score": chunk.get("score"),
        }
        for chunk in chunks
    ]

    return {
        "context": format_context(chunks),
        "sources": sources,
        "grounded": True,
        "retrieval_status": "relevant_context_found",
    }

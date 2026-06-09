from typing import Any


from app.agent.state import AgentState
from app.core.config import get_settings
from app.mcp.client import search_documents_via_mcp
from app.retrieval.service import format_context, search_documents


async def retrieve_documents(
    state: AgentState,
) -> dict[str, Any]:
    settings = get_settings()

    if settings.mcp_enabled:
        try:
            chunks = await search_documents_via_mcp(
                query=state["query"],
            )
            retrieval_status = "relevant_context_found_via_mcp"

        except Exception as exc:
            return {
                "context": "",
                "sources": [],
                "grounded": False,
                "retrieval_status": "mcp_service_unavailable",
                "answer": (
                    "The document retrieval service is temporarily "
                    "unavailable. Please try again later."
                ),
                "retrieval_error": str(exc),
            }
    else:
        chunks = await search_documents(
            query=state["query"],
        )
        retrieval_status = "relevant_context_found"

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
        "retrieval_status": retrieval_status,
    }

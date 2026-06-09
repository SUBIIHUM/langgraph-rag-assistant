from typing import Any

from mcp.server.fastmcp import FastMCP

from app.retrieval.documents import list_indexed_documents
from app.retrieval.service import search_documents


mcp = FastMCP(
    name="RAG Document Tools",
    instructions=(
        "Tools for searching and inspecting documents indexed "
        "by the LangGraph RAG assistant."
    ),
    host="0.0.0.0",
    port=8001,
    stateless_http=True,
    json_response=True,
)


@mcp.tool()
async def search_indexed_documents(
    query: str,
    top_k: int = 4,
) -> dict[str, Any]:
    """Search indexed documents for chunks relevant to a query."""
    normalized_query = query.strip()

    if not normalized_query:
        raise ValueError("Query must not be empty.")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")

    chunks = await search_documents(
        query=normalized_query,
        top_k=top_k,
    )

    results = [
        {
            "filename": chunk["filename"],
            "file_hash": chunk.get("file_hash"),
            "page": chunk.get("page"),
            "chunk_id": chunk.get("chunk_id"),
            "chunk_index": chunk.get("chunk_index"),
            "score": chunk.get("score"),
            "content": chunk["content"],
        }
        for chunk in chunks
    ]

    return {
        "query": normalized_query,
        "results_count": len(results),
        "results": results,
    }


@mcp.tool()
def list_documents() -> dict[str, Any]:
    """List documents currently stored in the vector database."""
    documents = list_indexed_documents()

    return {
        "documents_count": len(documents),
        "documents": documents,
    }


@mcp.tool()
def get_document_metadata(
    file_hash: str,
) -> dict[str, Any]:
    """Return metadata for one indexed document."""
    normalized_hash = file_hash.strip()

    if not normalized_hash:
        raise ValueError("file_hash must not be empty.")

    for document in list_indexed_documents():
        if document["file_hash"] == normalized_hash:
            return document

    raise ValueError("Document not found.")


def main() -> None:
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
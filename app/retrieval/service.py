from typing import Any

from app.core.config import get_settings
from app.retrieval.vector_store import vector_store


async def search_documents(
    query: str,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    settings = get_settings()

    if not query.strip():
        return []

    results = await vector_store.asimilarity_search_with_relevance_scores(
        query=query,
        k=top_k or settings.retrieval_top_k,
    )

    chunks: list[dict[str, Any]] = []

    for document, score in results:
        score = float(score)

        if score < settings.retrieval_score_threshold:
            continue

        chunks.append(
            {
                "content": document.page_content,
                "filename": document.metadata.get(
                    "filename",
                    "unknown",
                ),
                "file_hash": document.metadata.get("file_hash"),
                "chunk_id": document.metadata.get("chunk_id"),
                "chunk_index": document.metadata.get("chunk_index"),
                "page": document.metadata.get("page"),
                "score": score,
                "metadata": document.metadata,
            }
        )

    return chunks


def format_context(
    chunks: list[dict[str, Any]],
) -> str:
    if not chunks:
        return ""

    formatted_chunks: list[str] = []

    for index, chunk in enumerate(chunks, start=1):
        page = chunk.get("page")

        source_lines = [
            f"[Source {index}]",
            f"Filename: {chunk['filename']}",
        ]

        if page is not None:
            source_lines.append(f"Page: {page}")

        source_lines.extend(
            [
                f"Chunk: {chunk.get('chunk_index')}",
                f"Relevance: {chunk.get('score', 0):.4f}",
                "Content:",
                chunk["content"],
            ]
        )

        formatted_chunks.append("\n".join(source_lines))

    return "\n\n".join(formatted_chunks)

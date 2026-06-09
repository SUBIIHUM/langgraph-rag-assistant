from collections import defaultdict
from typing import Any

from app.retrieval.vector_store import vector_store


def list_indexed_documents() -> list[dict[str, Any]]:
    result = vector_store.get(
        include=["metadatas"],
    )

    documents: dict[str, dict[str, Any]] = defaultdict(dict)

    for metadata in result.get("metadatas", []):
        if not metadata:
            continue

        file_hash = metadata.get("file_hash")

        if not file_hash:
            continue

        if file_hash not in documents:
            documents[file_hash] = {
                "filename": metadata.get("filename", "unknown"),
                "file_hash": file_hash,
                "file_type": metadata.get("file_type", "unknown"),
                "chunks_count": 0,
            }

        documents[file_hash]["chunks_count"] += 1

    return list(documents.values())


def delete_document_by_hash(file_hash: str) -> int:
    result = vector_store.get(
        where={"file_hash": file_hash},
        include=["metadatas"],
    )

    ids = result.get("ids", [])

    if not ids:
        return 0

    vector_store.delete(ids=ids)

    return len(ids)

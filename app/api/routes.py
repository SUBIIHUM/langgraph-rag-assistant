from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.agent.graph import build_agent_graph
from app.observability.langfuse import create_langfuse_handler
from app.retrieval.documents import (
    delete_document_by_hash,
    list_indexed_documents,
)
from app.retrieval.ingestion import index_document
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    DocumentDeleteResponse,
    DocumentListResponse,
    UploadResponse,
)

router = APIRouter()
agent_graph = build_agent_graph()


@router.post(
    "/documents/upload",
    response_model=UploadResponse,
)
async def upload_document(
    file: Annotated[UploadFile, File(...)],
) -> UploadResponse:
    filename = file.filename or "unnamed.txt"

    try:
        content = await file.read()

        result = index_document(
            filename=filename,
            content=content,
        )

        return UploadResponse(**result)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Document indexing failed: {exc}",
        ) from exc

    finally:
        await file.close()


@router.post(
    "/chat",
    response_model=ChatResponse,
)
async def chat(
    request: ChatRequest,
) -> ChatResponse:
    initial_state = {
        "query": request.query,
        "answer": "",
        "route": "",
        "route_reason": "",
        "context": "",
        "sources": [],
        "grounded": False,
        "retrieval_status": "",
    }

    langfuse_handler = create_langfuse_handler()

    result = await agent_graph.ainvoke(
        initial_state,
        config={
            "callbacks": [langfuse_handler],
            "run_name": "rag-chat-request",
            "metadata": {
                "endpoint": "/chat",
                "query_length": len(request.query),
                "langfuse_tags": [
                    "langgraph",
                    "rag",
                    "ollama",
                ],
            },
        },
    )

    return ChatResponse(
        answer=result["answer"],
        route=result["route"],
        route_reason=result.get("route_reason"),
        sources=result.get("sources", []),
        grounded=result.get("grounded", False),
        retrieval_status=result.get("retrieval_status") or None,
    )


@router.get(
    "/documents",
    response_model=DocumentListResponse,
)
async def get_documents() -> DocumentListResponse:
    documents = list_indexed_documents()

    return DocumentListResponse(
        documents_count=len(documents),
        documents=documents,
    )


@router.delete(
    "/documents/{file_hash}",
    response_model=DocumentDeleteResponse,
)
async def delete_document(
    file_hash: str,
) -> DocumentDeleteResponse:
    chunks_deleted = delete_document_by_hash(file_hash)

    if chunks_deleted == 0:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return DocumentDeleteResponse(
        file_hash=file_hash,
        chunks_deleted=chunks_deleted,
        message="Document deleted successfully.",
    )

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.agent.graph import build_agent_graph
from app.retrieval.ingestion import index_text_document
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    UploadResponse,
)


router = APIRouter()
agent_graph = build_agent_graph()


@router.post(
    "/documents/upload",
    response_model=UploadResponse,
)
async def upload_document(
    file: UploadFile = File(...),
) -> UploadResponse:
    filename = file.filename or "unnamed.txt"

    try:
        content = await file.read()

        result = index_text_document(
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
    result = await agent_graph.ainvoke(
        {
            "query": request.query,
            "answer": "",
            "route": "",
            "context": "",
            "sources": [],
        }
    )

    return ChatResponse(
        answer=result["answer"],
        route=result["route"],
        sources=result.get("sources", []),
    )
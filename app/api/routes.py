from fastapi import APIRouter

from app.agent.graph import build_agent_graph
from app.schemas.chat import ChatRequest, ChatResponse


router = APIRouter()
agent_graph = build_agent_graph()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    result = await agent_graph.ainvoke(
        {
            "query": request.query,
            "answer": "",
            "route": "",
            "context": "",
        }
    )

    return ChatResponse(
        answer=result["answer"],
        route=result["route"],
    )
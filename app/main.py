from fastapi import FastAPI

from app.api.routes import router


app = FastAPI(
    title="LangGraph RAG Assistant",
    description="Production-oriented RAG agent built with FastAPI and LangGraph.",
    version="0.1.0",
)

app.include_router(router)


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "langgraph-rag-assistant",
    }
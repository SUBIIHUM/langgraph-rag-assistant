from langchain_ollama import ChatOllama

from app.core.config import get_settings


def create_llm() -> ChatOllama:
    settings = get_settings()

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.ollama_temperature,
    )


llm = create_llm()

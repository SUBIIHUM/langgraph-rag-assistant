from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "LangGraph RAG Assistant"

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_temperature: float = 0.0

    mcp_enabled: bool = False
    mcp_server_url: str = "http://127.0.0.1:8001/mcp"
    mcp_timeout_seconds: float = 30.0

    vector_store_path: Path = Path("data/chroma")
    upload_path: Path = Path("uploads")
    collection_name: str = "rag_documents"

    chunk_size: int = 700
    chunk_overlap: int = 100
    retrieval_top_k: int = 4
    retrieval_score_threshold: float = 0.45

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()

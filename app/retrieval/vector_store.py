from pathlib import Path

from langchain_chroma import Chroma

from app.core.config import get_settings
from app.llm.embeddings import embeddings


def create_vector_store() -> Chroma:
    settings = get_settings()

    persist_directory = Path(settings.vector_store_path)
    persist_directory.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
    )


vector_store = create_vector_store()

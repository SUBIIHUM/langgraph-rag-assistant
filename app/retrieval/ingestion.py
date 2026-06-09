import hashlib
from pathlib import Path
from uuid import uuid4

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.retrieval.vector_store import vector_store


def calculate_file_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def decode_text_file(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("utf-8", errors="replace")


def create_text_splitter() -> RecursiveCharacterTextSplitter:
    settings = get_settings()

    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

def document_exists(file_hash: str) -> bool:
    result = vector_store.get(
        where={"file_hash": file_hash},
        include=["metadatas"],
    )

    return bool(result.get("ids"))

def index_text_document(
    filename: str,
    content: bytes,
) -> dict[str, object]:
    if not filename.lower().endswith(".txt"):
        raise ValueError("Only TXT files are supported at this stage.")

    text = decode_text_file(content).strip()

    if not text:
        raise ValueError("The uploaded file is empty.")

    file_hash = calculate_file_hash(content)
    
    if document_exists(file_hash):
        return {
            "filename": filename,
            "file_hash": file_hash,
            "chunks_inserted": 0,
            "message": "This document is already indexed. Skipping.",
            }

    splitter = create_text_splitter()

    source_document = Document(
        page_content=text,
        metadata={
            "filename": filename,
            "file_hash": file_hash,
            "file_type": ".txt",
        },
    )

    chunks = splitter.split_documents([source_document])

    ids: list[str] = []

    for chunk_index, chunk in enumerate(chunks):
        chunk_id = str(uuid4())

        chunk.metadata.update(
            {
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
            }
        )

        ids.append(chunk_id)

    vector_store.add_documents(
        documents=chunks,
        ids=ids,
    )

    return {
        "filename": filename,
        "file_hash": file_hash,
        "chunks_inserted": len(chunks),
    }
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core.config import get_settings
from app.retrieval.vector_store import vector_store


SUPPORTED_FILE_TYPES = {".txt", ".pdf"}


def calculate_file_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def document_exists(file_hash: str) -> bool:
    result = vector_store.get(
        where={"file_hash": file_hash},
        include=["metadatas"],
    )

    return bool(result.get("ids"))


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


def load_txt_documents(
    filename: str,
    content: bytes,
    file_hash: str,
) -> list[Document]:
    text = decode_text_file(content).strip()

    if not text:
        raise ValueError("The uploaded TXT file is empty.")

    return [
        Document(
            page_content=text,
            metadata={
                "filename": filename,
                "file_hash": file_hash,
                "file_type": ".txt",
                "page": None,
            },
        )
    ]


def load_pdf_documents(
    filename: str,
    content: bytes,
    file_hash: str,
) -> list[Document]:
    try:
        reader = PdfReader(BytesIO(content))
    except Exception as exc:
        raise ValueError(
            "The uploaded file could not be read as a PDF."
        ) from exc

    documents: list[Document] = []

    for page_index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()

        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "filename": filename,
                    "file_hash": file_hash,
                    "file_type": ".pdf",
                    # Human-readable numbering starts from page 1.
                    "page": page_index + 1,
                },
            )
        )

    if not documents:
        raise ValueError(
            "No extractable text was found in the PDF. "
            "Scanned PDFs require OCR, which is not supported yet."
        )

    return documents


def load_source_documents(
    filename: str,
    content: bytes,
    file_hash: str,
) -> list[Document]:
    suffix = Path(filename).suffix.lower()

    if suffix == ".txt":
        return load_txt_documents(
            filename=filename,
            content=content,
            file_hash=file_hash,
        )

    if suffix == ".pdf":
        return load_pdf_documents(
            filename=filename,
            content=content,
            file_hash=file_hash,
        )

    supported = ", ".join(sorted(SUPPORTED_FILE_TYPES))
    raise ValueError(
        f"Unsupported file type. Supported types: {supported}."
    )


def index_document(
    filename: str,
    content: bytes,
) -> dict[str, Any]:
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_FILE_TYPES:
        supported = ", ".join(sorted(SUPPORTED_FILE_TYPES))
        raise ValueError(
            f"Unsupported file type. Supported types: {supported}."
        )

    if not content:
        raise ValueError("The uploaded file is empty.")

    file_hash = calculate_file_hash(content)

    if document_exists(file_hash):
        return {
            "filename": filename,
            "file_hash": file_hash,
            "chunks_inserted": 0,
            "message": "This document is already indexed. Skipping.",
        }

    source_documents = load_source_documents(
        filename=filename,
        content=content,
        file_hash=file_hash,
    )

    splitter = create_text_splitter()
    chunks = splitter.split_documents(source_documents)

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
        "message": "Document uploaded and indexed successfully.",
    }
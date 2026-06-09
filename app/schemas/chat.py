from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
        examples=["What information is contained in the report?"],
    )


class SourceItem(BaseModel):
    filename: str
    chunk_id: str | None = None
    chunk_index: int | None = None
    page: int | None = None
    score: float | None = None

class ChatResponse(BaseModel):
    answer: str
    route: str
    route_reason: str | None = None
    sources: list[SourceItem] = Field(default_factory=list)
    grounded: bool = False
    retrieval_status: str | None = None


class UploadResponse(BaseModel):
    filename: str
    file_hash: str
    chunks_inserted: int
    message: str

class DocumentItem(BaseModel):
    filename: str
    file_hash: str
    file_type: str
    chunks_count: int


class DocumentListResponse(BaseModel):
    documents_count: int
    documents: list[DocumentItem]


class DocumentDeleteResponse(BaseModel):
    file_hash: str
    chunks_deleted: int
    message: str


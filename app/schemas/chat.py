from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
        examples=["What information is contained in the report?"],
    )


class ChatResponse(BaseModel):
    answer: str
    route: str
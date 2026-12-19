from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    message: str


class UploadResponse(BaseModel):
    filename: str
    chunks_created: int
    message: str


class DocumentItem(BaseModel):
    filename: str
    chunk_count: int


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)


class SourceItem(BaseModel):
    filename: str
    excerpt: str
    relevance: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]

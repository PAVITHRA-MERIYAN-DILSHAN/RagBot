from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from openai import APIError

from rag_bot.config import get_settings
from rag_bot.document_loader import extract_text_from_upload
from rag_bot.rag_service import RAGService
from rag_bot.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentItem,
    HealthResponse,
    UploadResponse,
)
from rag_bot.text_processing import chunk_text
from rag_bot.vector_store import SQLiteVectorStore

settings = get_settings()
store = SQLiteVectorStore(settings.database_path)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(
    title="First RAG Bot API",
    description="Upload documents and ask questions using retrieval-augmented generation.",
    version="0.1.0",
    lifespan=lifespan,
)


def get_rag_service() -> RAGService:
    try:
        return RAGService(settings, store)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@app.get("/", response_model=HealthResponse)
async def root() -> HealthResponse:
    return HealthResponse(status="ok", message="First RAG Bot API is running.")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", message="Service is healthy.")


@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    filename, text = await extract_text_from_upload(file, settings.max_upload_mb)
    chunks = chunk_text(
        text,
        chunk_size_words=settings.chunk_size_words,
        overlap_words=settings.chunk_overlap_words,
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="No usable text could be chunked.")

    service = get_rag_service()
    try:
        count = await service.ingest(filename, chunks)
    except APIError as exc:
        raise HTTPException(
            status_code=502,
            detail="The AI provider request failed. Check your API key, model names, and connection.",
        ) from exc

    return UploadResponse(
        filename=filename,
        chunks_created=count,
        message="Document processed and added to the knowledge base.",
    )


@app.get("/documents", response_model=list[DocumentItem])
async def list_documents() -> list[DocumentItem]:
    return [DocumentItem(**item) for item in store.list_documents()]


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    service = get_rag_service()
    try:
        answer, sources = await service.answer_question(
            request.question,
            top_k=request.top_k or settings.default_top_k,
        )
    except APIError as exc:
        raise HTTPException(
            status_code=502,
            detail="The AI provider request failed. Check your API key, model names, and connection.",
        ) from exc
    return ChatResponse(answer=answer, sources=sources)

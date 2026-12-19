from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    openai_api_key: SecretStr | None = None
    chat_model: str = "gpt-6-luna"
    embedding_model: str = "text-embedding-3-small"
    database_path: str = ".data/rag.db"
    chunk_size_words: int = Field(default=250, ge=50, le=2000)
    chunk_overlap_words: int = Field(default=40, ge=0, le=500)
    default_top_k: int = Field(default=4, ge=1, le=10)
    max_upload_mb: int = Field(default=10, ge=1, le=50)

    @field_validator("chunk_overlap_words")
    @classmethod
    def overlap_must_be_smaller_than_chunk(cls, value: int, info):
        chunk_size = info.data.get("chunk_size_words", 250)
        if value >= chunk_size:
            raise ValueError("chunk_overlap_words must be smaller than chunk_size_words")
        return value


@lru_cache

def get_settings() -> Settings:
    return Settings()

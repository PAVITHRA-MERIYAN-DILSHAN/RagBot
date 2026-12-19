import json
import math
import sqlite3
from pathlib import Path
from typing import Any


class SQLiteVectorStore:
    """A tiny SQLite-backed vector store for learning and small local projects."""

    def __init__(self, database_path: str) -> None:
        self.database_path = database_path
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_document_chunks_filename "
                "ON document_chunks(filename)"
            )

    def add_chunks(
        self, filename: str, chunks: list[str], embeddings: list[list[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")
        rows = [
            (filename, chunk, json.dumps(embedding))
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]
        with self._connect() as connection:
            connection.executemany(
                "INSERT INTO document_chunks (filename, content, embedding) VALUES (?, ?, ?)",
                rows,
            )

    def search(self, query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT filename, content, embedding FROM document_chunks"
            ).fetchall()

        matches: list[dict[str, Any]] = []
        for row in rows:
            stored_embedding = json.loads(row["embedding"])
            similarity = cosine_similarity(query_embedding, stored_embedding)
            matches.append(
                {
                    "filename": row["filename"],
                    "content": row["content"],
                    "score": similarity,
                }
            )
        matches.sort(key=lambda item: item["score"], reverse=True)
        return matches[:top_k]

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT filename, COUNT(*) AS chunk_count
                FROM document_chunks
                GROUP BY filename
                ORDER BY filename COLLATE NOCASE
                """
            ).fetchall()
        return [dict(row) for row in rows]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Return cosine similarity; safely handle empty or mismatched vectors."""
    if len(left) != len(right) or not left:
        return 0.0
    dot_product = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot_product / (left_norm * right_norm)

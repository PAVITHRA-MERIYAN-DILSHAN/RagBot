import pytest

from rag_bot.text_processing import chunk_text, clean_text
from rag_bot.vector_store import cosine_similarity


def test_clean_text_normalizes_whitespace() -> None:
    assert clean_text("  hello\tworld  \n\n\n next  ") == "hello world\n\n next"


def test_chunk_text_returns_overlapping_chunks() -> None:
    words = [f"word{i}" for i in range(11)]
    chunks = chunk_text(" ".join(words), chunk_size_words=5, overlap_words=2)

    assert chunks == [
        "word0 word1 word2 word3 word4",
        "word3 word4 word5 word6 word7",
        "word6 word7 word8 word9 word10",
    ]


def test_chunk_text_returns_empty_list_for_empty_text() -> None:
    assert chunk_text("   ") == []


def test_chunk_text_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_text("some words", chunk_size_words=5, overlap_words=5)


def test_cosine_similarity() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_sqlite_vector_store_persists_and_ranks_chunks(tmp_path) -> None:
    from rag_bot.vector_store import SQLiteVectorStore

    store = SQLiteVectorStore(str(tmp_path / "test.db"))
    store.add_chunks(
        "guide.txt",
        ["support is open on weekdays", "the office has a blue door"],
        [[1.0, 0.0], [0.0, 1.0]],
    )

    results = store.search([0.9, 0.1], top_k=1)
    assert results[0]["content"] == "support is open on weekdays"
    assert store.list_documents() == [{"filename": "guide.txt", "chunk_count": 2}]

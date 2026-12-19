import re


def clean_text(text: str) -> str:
    """Normalize whitespace without removing paragraph boundaries."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text.strip()


def chunk_text(text: str, chunk_size_words: int = 250, overlap_words: int = 40) -> list[str]:
    """Split text into overlapping word-based chunks.

    This simple strategy is useful for a first RAG project. More advanced projects
    can split by headings, paragraphs, or token counts.
    """
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be greater than zero")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be >= 0 and smaller than chunk_size_words")

    words = clean_text(text).split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size_words - overlap_words
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size_words]).strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size_words >= len(words):
            break
    return chunks

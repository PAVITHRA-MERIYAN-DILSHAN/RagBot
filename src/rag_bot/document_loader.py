from io import BytesIO
from pathlib import Path

from fastapi import HTTPException, UploadFile, status
from pypdf import PdfReader

from rag_bot.text_processing import clean_text

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


async def extract_text_from_upload(file: UploadFile, max_upload_mb: int) -> tuple[str, str]:
    """Read an uploaded supported file and return (filename, extracted text)."""
    filename = Path(file.filename or "uploaded-file").name
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type. Allowed extensions: {allowed}",
        )

    content = await file.read(max_upload_mb * 1024 * 1024 + 1)
    if len(content) > max_upload_mb * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File is too large. Maximum upload size is {max_upload_mb} MB.",
        )
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        if extension == ".pdf":
            reader = PdfReader(BytesIO(content))
            extracted = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            extracted = content.decode("utf-8-sig")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read this file.") from exc

    extracted = clean_text(extracted)
    if not extracted:
        raise HTTPException(
            status_code=400,
            detail="No readable text was found. Scanned PDFs need OCR before upload.",
        )
    return filename, extracted

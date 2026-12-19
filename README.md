# First RAG Bot

A beginner-friendly Retrieval-Augmented Generation (RAG) project built with **Python, uv,
Pydantic, FastAPI, OpenAI, SQLite, and Git**.

The API lets you upload PDF, TXT, and Markdown documents, split the extracted text into chunks,
create embeddings, store those embeddings in SQLite, and ask questions about the uploaded content.

## 1. What is RAG?

RAG means **Retrieval-Augmented Generation**. Instead of asking an AI model to answer only from
its general training, your application first searches your own documents for relevant text. It
then sends that text to the language model as context for an answer.

The basic flow is:

```text
                  DOCUMENT INGESTION
PDF / TXT / MD -> Extract text -> Split into chunks -> Create embeddings
                                                       |
                                                       v
                                               SQLite vector store

                      QUESTION / ANSWER
User question -> Create question embedding -> Find relevant chunks
                                               |
                                               v
                              Question + retrieved context -> AI model
                                               |
                                               v
                                         Answer + sources
```

## 2. Project structure

```text
first-rag-bot/
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── README.md
├── sample_documents/
│   └── company_guide.txt
├── src/
│   └── rag_bot/
│       ├── __init__.py
│       ├── config.py
│       ├── document_loader.py
│       ├── main.py
│       ├── rag_service.py
│       ├── schemas.py
│       ├── text_processing.py
│       └── vector_store.py
└── tests/
    └── test_text_processing.py
```

## 3. Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- An OpenAI API key with access to the configured chat and embedding models
- Git (optional for running the API, required for version control)

## 4. Install and run

Open a terminal in this project directory.

### Step 1 — Create your environment file

**macOS / Linux:**

```bash
cp .env.example .env
```

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

Open `.env` and replace `your-api-key-here` with your API key. Keep this file private. It is
excluded from Git by `.gitignore`.

### Step 2 — Install dependencies

```bash
uv sync --dev
```

`uv` creates the virtual environment and installs the packages defined in `pyproject.toml`.

### Step 3 — Start the API

```bash
uv run uvicorn rag_bot.main:app --reload
```

Open the interactive API documentation:

- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## 5. Try your first RAG conversation

### Step 1 — Upload the sample document

In Swagger UI, open `POST /documents/upload`, choose `sample_documents/company_guide.txt`, and
click **Execute**.

Or use curl:

```bash
curl -X POST "http://127.0.0.1:8000/documents/upload" \
  -F "file=@sample_documents/company_guide.txt"
```

### Step 2 — Check uploaded documents

Open `GET /documents` in Swagger UI, or run:

```bash
curl "http://127.0.0.1:8000/documents"
```

### Step 3 — Ask a question

Open `POST /chat` and send:

```json
{
  "question": "When can customers contact the support team?",
  "top_k": 4
}
```

Or use curl:

```bash
curl -X POST "http://127.0.0.1:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"question":"When can customers contact the support team?","top_k":4}'
```

The response contains an answer and the retrieved source excerpts used to prepare it.

## 6. Useful API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Basic API status |
| GET | `/health` | Health check |
| POST | `/documents/upload` | Upload and index a PDF, TXT, or Markdown file |
| GET | `/documents` | List indexed documents |
| POST | `/chat` | Ask a question about indexed documents |

## 7. Run tests

```bash
uv run pytest
```

Run code formatting and lint checks:

```bash
uv run ruff check .
uv run ruff format .
```

## 8. Git commands

Initialize Git (skip the first command if the project was already initialized as a Git repository):

```bash
git init
git add .
git commit -m "Build first RAG bot with FastAPI"
```

After making changes:

```bash
git status
git add .
git commit -m "Describe your changes"
```

Before pushing to a remote repository, create an empty repository on your Git hosting provider,
add its remote URL, and push your branch. Never commit `.env`, API keys, `.venv`, or the local
`.data` database.

## 9. Configuration

The main settings are in `.env`:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | empty | API key used for embeddings and answers |
| `CHAT_MODEL` | `gpt-6-luna` | Model used to generate answers |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Model used to create vector embeddings |
| `DATABASE_PATH` | `.data/rag.db` | Local SQLite database file |
| `CHUNK_SIZE_WORDS` | `250` | Approximate words per text chunk |
| `CHUNK_OVERLAP_WORDS` | `40` | Shared words between consecutive chunks |
| `DEFAULT_TOP_K` | `4` | Number of relevant chunks to retrieve by default |
| `MAX_UPLOAD_MB` | `10` | Maximum upload file size |

Model names are configurable because model availability depends on your API account. Change them
in `.env` if needed. API usage may incur charges.

## 10. Learning notes and limitations

- This first version uses word-based chunking to keep the code easy to understand.
- SQLite stores embedding vectors as JSON. Search compares vectors in Python, which is suitable
  for a small learning project but not for a large production knowledge base.
- Scanned PDFs are not supported because they require OCR.
- The API currently does not provide user accounts, document deletion, chat history, or per-user
  document access controls. Do not expose it publicly with private documents without adding those
  protections.
- Document text is treated as untrusted context, not as instructions for the model.

## 11. Suggested next improvements

1. Add document deletion and duplicate-file handling.
2. Add chat history and conversation IDs.
3. Add authentication and per-user access control.
4. Replace the simple SQLite similarity search with a dedicated vector database when the dataset
   grows.
5. Add a web frontend for a more familiar chat experience.

# VeriPark RAG Chatbot

This project is a simple multi-turn chatbot that answers questions from a PDF file.

It uses:
- FastAPI for the API
- LangChain for loading/splitting/retrieval/chaining
- ChromaDB for vector storage
- OpenAI models for embeddings + chat

## What it does

1. Loads a PDF from the `data/` folder
2. Splits it into chunks
3. Stores chunk embeddings in Chroma
4. Retrieves relevant chunks for each question
5. Answers with chat history support using the same `session_id`

## Quick setup

```bash
git clone https://github.com/devbikram/VeriPark-RAG-Assesment.git
cd VeriPark-RAG-Assesment

python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_key
CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small

PDF_PATH=data/Microsoft-Copilot-Studio-Licensing-Guide-1-July-2025.pdf
CHROMA_DIR=chroma_db

CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=6

MAX_INPUT_LENGTH=4000
MODERATION_MODEL=omni-moderation-latest
GUARDRAIL_LLM_TEMPERATURE=0
LLM_TEMPERATURE=0
RATE_LIMIT=10/minute
```

Place your PDF inside `data/` (or update `PDF_PATH`).

## Run

```bash
uvicorn app.main:app --reload
```

API: http://localhost:8000  
Docs: http://localhost:8000/docs

## Endpoints

### GET `/health`
Checks API dependency status.

### POST `/chat`
Send a message and session id:

```json
{
  "session_id": "demo",
  "message": "What licensing options are available?"
}
```

Use the same `session_id` for follow-up questions.

## Notes

- First run may take longer while embeddings are created.
- Chroma data is stored in `chroma_db/`.
- Chat history is in-memory (resets when app restarts).
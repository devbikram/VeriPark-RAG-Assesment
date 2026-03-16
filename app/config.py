import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
    CHAT_MODEL: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    PDF_PATH: str = os.getenv("PDF_PATH", "data/Microsoft-Copilot-Studio-Licensing-Guide-1-July-2025.pdf")
    CHROMA_DIR: str = os.getenv("CHROMA_DIR", "chroma_db")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    TOP_K: int = int(os.getenv("TOP_K", "4"))
    PROMPT_VERSION: str = os.getenv("PROMPT_VERSION", "v1")
    MAX_INPUT_LENGTH: int = int(os.getenv("MAX_INPUT_LENGTH", "2000"))
    MODERATION_MODEL: str = os.getenv("MODERATION_MODEL", "omni-moderation-latest")
    GUARDRAIL_LLM_TEMPERATURE: float = float(os.getenv("GUARDRAIL_LLM_TEMPERATURE", "0"))
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    RATE_LIMIT: str = os.getenv("RATE_LIMIT", "10/minute")


settings = Settings()

if not settings.OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set. Add it to your .env file.")
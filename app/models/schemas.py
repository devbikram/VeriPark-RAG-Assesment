from pydantic import BaseModel, Field

from app.config import settings


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique session id for conversation memory")
    message: str = Field(..., max_length=settings.MAX_INPUT_LENGTH, description="User question")


class ChatResponse(BaseModel):
    session_id: str
    answer: str


class HealthResponse(BaseModel):
    status: str  # "ok" or "degraded"
    dependencies: dict[str, str] = {}
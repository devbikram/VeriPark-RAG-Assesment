from fastapi import APIRouter, HTTPException, Request

from app.config import settings
from app.limiter import limiter
from app.models.schemas import ChatRequest, ChatResponse, HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request):
    dependencies: dict[str, str] = {}

    # Ask the service to check its own dependencies
    chat_service = request.app.state.chat_service
    dependencies.update(chat_service.health())

    # Check whether an OpenAI API key is present (avoids a costly live ping)
    dependencies["openai"] = "ok" if settings.OPENAI_API_KEY else "missing key"

    overall = "ok" if all(v == "ok" for v in dependencies.values()) else "degraded"
    return HealthResponse(status=overall, dependencies=dependencies)


@router.post("/chat", response_model=ChatResponse)
@limiter.limit(settings.RATE_LIMIT)
def chat(body: ChatRequest, request: Request):
    try:
        chat_service = request.app.state.chat_service
        answer = chat_service.ask(
            session_id=body.session_id,
            message=body.message
        )
        return ChatResponse(session_id=body.session_id, answer=answer)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
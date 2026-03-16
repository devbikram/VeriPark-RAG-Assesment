from contextlib import asynccontextmanager

from fastapi import FastAPI
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.api.routes import router
from app.limiter import limiter
from app.services.chat_chain import RAGChatService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.chat_service = RAGChatService()
    yield
    # cleanup (if needed) goes here


app = FastAPI(
    title="VeriPark FastAPI LangChain RAG Chatbot",
    version="1.0.0",
    lifespan=lifespan,
)

# Attach rate limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

app.include_router(router)
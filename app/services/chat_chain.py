from operator import itemgetter

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI

from app.config import settings
from app.prompts.prompt_manager import get_prompt
from app.services.guardrails import GuardrailViolation, validate_input, validate_output
from app.services.memory import get_session_history
from app.services.vector_store import build_or_load_vectorstore


def format_docs(docs: list[Document]) -> str:
    # Tag each chunk with its source file and page number before sending to the LLM
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        ref = f"[Source: {source}, Page: {page}]" if page is not None else f"[Source: {source}]"
        parts.append(f"{ref}\n{doc.page_content}")
    return "\n\n".join(parts)


class RAGChatService:
    def __init__(self):
        # Connect to the vector store (builds it from the PDF on first run)
        self.vectorstore = build_or_load_vectorstore()
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": settings.TOP_K}
        )

        self.llm = ChatOpenAI(
            model=settings.CHAT_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=settings.LLM_TEMPERATURE,
        )

        self.prompt = get_prompt(settings.PROMPT_VERSION)

        # Build the RAG pipeline: use the question to fetch relevant chunks,
        # format them with source references, then pass everything to the LLM.
        rag_chain = (
            {
                "context": itemgetter("question") | self.retriever | RunnableLambda(format_docs),
                "question": itemgetter("question"),
                "chat_history": itemgetter("chat_history"),
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

        # Wrap the chain so chat history is injected and saved automatically per session
        self.chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="question",
            history_messages_key="chat_history",
        )

    def health(self) -> dict[str, str]:
        # Probe ChromaDB and report status — called by the /health endpoint
        try:
            self.vectorstore._collection.count()
            return {"chromadb": "ok"}
        except Exception:
            return {"chromadb": "unavailable"}

    def ask(self, session_id: str, message: str) -> str:
        # Block empty, too-long, harmful, or injection attempts before hitting the LLM
        try:
            safe_message = validate_input(message)
        except GuardrailViolation as exc:
            return f"[Blocked] {exc}"

        raw_answer = self.chain.invoke(
            {"question": safe_message},
            config={"configurable": {"session_id": session_id}},
        )

        # Check the LLM's response before sending it back
        try:
            answer = validate_output(raw_answer)
        except GuardrailViolation as exc:
            # Roll back the last exchange from history since the answer was blocked
            history = get_session_history(session_id)
            history.messages = history.messages[:-2]
            return f"[Blocked] {exc}"

        return answer
import os

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from app.config import settings
from app.services.document_loader import load_and_split_documents


def get_embeddings():
    # Uses OpenAI's embedding model to convert text into vectors
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.OPENAI_API_KEY,
    )


def build_or_load_vectorstore():
    embeddings = get_embeddings()

    # If a persisted DB already exists, load it directly to avoid re-embedding the PDF
    if os.path.exists(settings.CHROMA_DIR) and os.listdir(settings.CHROMA_DIR):
        return Chroma(
            persist_directory=settings.CHROMA_DIR,
            embedding_function=embeddings,
        )

    # First run: load the PDF, split into chunks, embed and persist to disk
    chunks = load_and_split_documents()
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=settings.CHROMA_DIR,
    )
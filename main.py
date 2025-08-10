"""Запуск FastAPI‑сервиса для RAG Q&A.

Приложение инициализирует пайплайн RAG при старте и предоставляет
эндпоинт `/ask`, который принимает вопрос и возвращает ответ с цитатами.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Tuple

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .embedding import get_embedding_model
from .retrieval import RAGPipeline
from .vector_db import (
    load_documents as load_doc_store,
    load_faiss_index,
)


class AskRequest(BaseModel):
    """Схема запроса для эндпоинта /ask."""

    query: str
    k: int = 4


class AskResponse(BaseModel):
    """Схема ответа для эндпоинта /ask."""

    answer: str
    citations: List[Tuple[int, str]]


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    """Создаёт и кэширует экземпляр RAGPipeline.

    Загружает индекс и документы из путей, указанных в переменных окружения
    `INDEX_PATH` и `DOCS_STORE_PATH`.  Параметр `EMBEDDING_MODEL` определяет
    модель эмбеддингов.
    """
    idx_path = os.getenv("INDEX_PATH", "data/index.faiss")
    docs_path = os.getenv("DOCS_STORE_PATH", "data/docs.pkl")
    if not os.path.exists(idx_path) or not os.path.exists(docs_path):
        raise RuntimeError("Индекс или документы не найдены. Сначала выполните индексацию.")
    index = load_faiss_index(idx_path)
    documents = load_doc_store(docs_path)
    embedding_model = get_embedding_model()
    return RAGPipeline(embedding_model, index, documents)


app = FastAPI(title="RAG Q&A over Docs", description="Простой сервис Retrieval‑Augmented Generation", version="0.1.0")


@app.post("/ask", response_model=AskResponse)
async def ask_endpoint(request: AskRequest) -> AskResponse:
    """Принимает вопрос и возвращает ответ с цитатами."""
    pipeline = get_pipeline()
    try:
        answer, citations = pipeline.ask(request.query, k=request.k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return AskResponse(answer=answer, citations=citations)
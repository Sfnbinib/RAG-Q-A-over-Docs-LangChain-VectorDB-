"""Top-level package for RAG Q&A over Docs.

Этот пакет реализует простой сервис Retrieval‑Augmented Generation (RAG) для вопросов и ответов по документам.  Он предоставляет CLI для индексации и запросов, FastAPI‑приложение и модуль оценки качества.
"""

from .retrieval import RAGPipeline  # noqa: F401
from .cli import app  # noqa: F401  # для Typer CLI
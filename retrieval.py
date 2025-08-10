"""Оркестрация компонентов RAG.

Класс `RAGPipeline` связывает вместе загрузку эмбеддингов, поиск похожих
фрагментов и генерацию ответа.  Для генерации он использует функцию из
`generation.py`, а для поиска — индекс FAISS из `vector_db.py`.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .embedding import EmbeddingModel, get_embedding_model
from .generation import generate_answer
from .vector_db import search


class RAGPipeline:
    """Пайплайн Retrieval‑Augmented Generation.

    Этот класс инкапсулирует весь процесс: получение эмбеддингов запроса,
    поиск релевантных документов, генерация ответа и возвращение
    цитат (идентификаторы и фрагменты исходных документов).
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        index,
        documents: List[str],
    ) -> None:
        self.embedding_model = embedding_model
        self.index = index
        self.documents = documents

    def ask(self, question: str, k: int = 4) -> Tuple[str, List[Tuple[int, str]]]:
        """Отвечает на вопрос с помощью RAG.

        Args:
            question: текст вопроса.
            k: количество фрагментов, извлекаемых из базы.

        Returns:
            Кортеж `(answer, citations)`, где `answer` — сгенерированный ответ,
            `citations` — список пар `(doc_id, snippet)`.
        """
        # Получаем эмбеддинг запроса
        query_emb = self.embedding_model.embed_texts([question])[0]
        scores, indices = search(self.index, query_emb, k=k)
        # Извлекаем соответствующие фрагменты
        snippets: List[str] = []
        citations: List[Tuple[int, str]] = []
        for idx in indices[0]:
            # Безопасная проверка границ
            if 0 <= idx < len(self.documents):
                snippet = self.documents[idx]
            else:
                snippet = ""
            snippets.append(snippet)
            citations.append((int(idx), snippet[:200]))  # ограничиваем длину снаппета
        # Генерируем ответ на основе вопроса и найденных фрагментов
        answer = generate_answer(question, snippets)
        return answer, citations
"""Генерация ответа для RAG.

Этот модуль инкапсулирует обращение к языковой модели.  По умолчанию
используется API OpenAI `ChatCompletion`.  Если API‑ключ не указан или
пакет `openai` недоступен, возвращается простая конкатенация
фрагментов документов в качестве ответа.
"""

from __future__ import annotations

import os
from typing import Iterable, List

try:
    import openai  # type: ignore
except ImportError:  # pragma: no cover
    openai = None  # type: ignore


def generate_answer(question: str, context_docs: Iterable[str]) -> str:
    """Генерирует ответ на вопрос, используя языковую модель.

    Args:
        question: вопрос пользователя.
        context_docs: список релевантных фрагментов документов.

    Returns:
        Строка с ответом.  Если OpenAI недоступен, возвращает
        объединённые фрагменты документов.
    """
    # Собираем контекст
    context = "\n".join(context_docs)
    if openai is None or not os.getenv("OPENAI_API_KEY"):
        # Без доступа к API просто возвращаем контекст
        return context
    messages = [
        {"role": "system", "content": "Вы отвечаете на вопросы по документам."},
        {
            "role": "user",
            "content": (
                f"Контекст:\n{context}\n\n"
                f"Вопрос: {question}\n\n"
                "Дайте краткий ответ, опираясь только на контекст."
            ),
        },
    ]
    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=messages,
        temperature=0.2,
        max_tokens=256,
    )
    answer = response["choices"][0]["message"]["content"].strip()
    return answer
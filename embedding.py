"""Модуль для получения эмбеддингов документов и запросов.

Здесь определён абстрактный интерфейс `EmbeddingModel`, а также две реализации:

* `OpenAIEmbeddingModel` — использует API OpenAI для получения эмбеддингов текста.
* `SentenceTransformerEmbeddingModel` — использует локальную модель из
  библиотеки `sentence_transformers`.  Этот вариант подходит для офлайн‑работы.

Можно реализовать собственные модели, наследуя `EmbeddingModel` и реализуя
метод `embed_texts`.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Iterable, List

import numpy as np

try:
    import openai  # type: ignore
except ImportError:  # pragma: no cover
    openai = None

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except ImportError:  # pragma: no cover
    SentenceTransformer = None

from tenacity import retry, stop_after_attempt, wait_exponential


class EmbeddingModel(ABC):
    """Абстрактный класс для моделей эмбеддингов."""

    @abstractmethod
    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        """Преобразует последовательность строк в массив эмбеддингов.

        Args:
            texts: последовательность входных строк.

        Returns:
            `np.ndarray` формы `(n, d)`, где `n` — количество строк, `d` —
            размерность эмбеддинга.
        """
        raise NotImplementedError


class OpenAIEmbeddingModel(EmbeddingModel):
    """Модель эмбеддингов на базе OpenAI.

    Использует эндпоинт `/embeddings` для получения эмбеддингов.  Требует
    ключ `OPENAI_API_KEY` в переменных окружения.  По умолчанию
    используется модель `text-embedding-ada-002`.
    """

    def __init__(self, model_name: str = "text-embedding-ada-002") -> None:
        if openai is None:
            raise ImportError("openai package is required for OpenAIEmbeddingModel")
        self.model_name = model_name
        # Считываем ключ из окружения; переменная называется OPENAI_API_KEY
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in environment")
        openai.api_key = api_key

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        """Получает эмбеддинги для списка строк.

        Делает один батч‑запрос к OpenAI.  При сетевых ошибках пытается
        выполнить повтор через `tenacity`.
        """
        if openai is None:  # pragma: no cover
            raise ImportError("openai package is required")
        texts_list = list(texts)
        response = openai.Embedding.create(input=texts_list, model=self.model_name)
        embeddings = [item["embedding"] for item in response["data"]]
        return np.array(embeddings, dtype=np.float32)


class SentenceTransformerEmbeddingModel(EmbeddingModel):
    """Модель эмбеддингов на базе локальных `sentence_transformers`.

    По умолчанию использует компактную модель `all-MiniLM-L6-v2`.  Этот вариант
    пригоден для офлайн‑работы и не требует API‑ключей.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        if SentenceTransformer is None:
            raise ImportError(
                "sentence_transformers package is required for SentenceTransformerEmbeddingModel"
            )
        # Загрузка модели может занять время; загружаем при инициализации
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        """Возвращает эмбеддинги для списка строк."""
        embeddings = self.model.encode(list(texts), batch_size=32, convert_to_numpy=True)
        return embeddings.astype(np.float32)


def get_embedding_model(name: str | None = None) -> EmbeddingModel:
    """Фабрика моделей эмбеддингов.

    Args:
        name: название модели.  Допустимые значения: `openai`, `sentence-transformer`.
            Если `None`, читается из переменной окружения `EMBEDDING_MODEL`.

    Returns:
        Экземпляр `EmbeddingModel`.

    Raises:
        ValueError: если указанное имя не поддерживается.
        ImportError: если требуемый пакет не установлен.
    """
    model_name = name or os.getenv("EMBEDDING_MODEL", "openai").lower()
    if model_name in {"openai", "openai-embedding", "ada"}:
        return OpenAIEmbeddingModel()
    if model_name in {"sentence-transformer", "sentence_transformer", "st"}:
        return SentenceTransformerEmbeddingModel()
    raise ValueError(f"Unsupported embedding model: {model_name}")
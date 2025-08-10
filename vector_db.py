"""Модуль для управления векторной базой FAISS.

FAISS — это библиотека от Facebook для эффективного поиска похожих
векторов.  Здесь реализованы функции для создания индекса, сохранения
и загрузки его из файла, а также выполнения поиска ближайших соседей.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None  # type: ignore


def build_faiss_index(embeddings: np.ndarray) -> "faiss.IndexFlatIP":
    """Создаёт индекс FAISS на основе массива эмбеддингов.

    Для поиска по косинусной близости используется `IndexFlatIP` (inner product).
    Перед построением векторы нормализуются до единичной длины, чтобы косинус
    соответствовал скалярному произведению.

    Args:
        embeddings: массив размера `(n, d)`.

    Returns:
        Индекс `faiss.IndexFlatIP`.

    Raises:
        ImportError: если пакет `faiss` не установлен.
    """
    if faiss is None:
        raise ImportError("faiss package is required to build FAISS index")
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array")
    # Нормализуем векторы
    normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    dim = normalized.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(normalized.astype(np.float32))
    return index


def save_faiss_index(index: "faiss.Index", path: str) -> None:
    """Сохраняет индекс FAISS на диск."""
    if faiss is None:
        raise ImportError("faiss package is required to save FAISS index")
    faiss.write_index(index, path)


def load_faiss_index(path: str) -> "faiss.Index":
    """Загружает индекс FAISS из файла."""
    if faiss is None:
        raise ImportError("faiss package is required to load FAISS index")
    return faiss.read_index(path)


def save_documents(docs: List[str], path: str) -> None:
    """Сериализует список документов в файл с помощью pickle."""
    with open(path, "wb") as f:
        pickle.dump(docs, f)


def load_documents(path: str) -> List[str]:
    """Загружает список документов из файла pickle."""
    with open(path, "rb") as f:
        return pickle.load(f)


def search(index: "faiss.Index", query_embedding: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Выполняет поиск ближайших соседей по индексу.

    Векторы нормализуются перед поиском.  Индекс должен быть построен на
    нормализованных векторах (`IndexFlatIP`).

    Args:
        index: индекс FAISS.
        query_embedding: эмбеддинг запроса формы `(d,)`.
        k: количество ближайших соседей.

    Returns:
        Кортеж `(scores, indices)`: массивы формы `(1, k)`, где `scores` —
        скалярные произведения (чем больше, тем ближе), `indices` —
        индексы документов.
    """
    # Нормализуем запрос
    norm = np.linalg.norm(query_embedding)
    if norm == 0:
        normalized = query_embedding[np.newaxis, :]
    else:
        normalized = query_embedding[np.newaxis, :] / norm
    scores, indices = index.search(normalized.astype(np.float32), k)
    return scores, indices
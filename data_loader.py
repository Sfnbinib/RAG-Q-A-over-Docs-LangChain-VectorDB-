"""Модуль для загрузки и разбиения документов.

В этом модуле содержатся функции для извлечения текста из PDF‑ и Markdown‑файлов, а также для разбиения длинных текстов на небольшие фрагменты.  Фрагменты удобны для последующей обработки: получение эмбеддингов, поиск и генерация.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
from pdfminer.high_level import extract_text


def load_documents(paths: Sequence[str]) -> List[str]:
    """Загружает документы из списка файлов.

    Поддерживаются файлы с расширениями `.pdf` и `.md`/`.markdown`.  Для PDF
    используется `pdfminer.six`, для Markdown — простое чтение как текста.

    Args:
        paths: последовательность путей к файлам.

    Returns:
        Список строк, содержащих текст каждого документа.

    Raises:
        FileNotFoundError: если указанный файл не существует.
        ValueError: если расширение файла не поддерживается.
    """
    docs: List[str] = []
    for p in paths:
        path = Path(p)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            text = extract_text(str(path))
        elif suffix in {".md", ".markdown"}:
            text = path.read_text(encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
        # Очистка лишних пробелов
        docs.append("\n".join(line.strip() for line in text.splitlines() if line.strip()))
    return docs


def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Разбивает текст на перекрывающиеся фрагменты.

    Текст сначала разбивается по абзацам, затем строятся окна фиксированного размера
    с заданным перекрытием.  Это позволяет сохранить контекст между фрагментами
    для дальнейшего поиска.

    Args:
        text: исходный текст.
        chunk_size: максимальная длина одного фрагмента (в символах).
        overlap: количество символов перекрытия между соседними фрагментами.

    Returns:
        Список фрагментов текста.
    """
    # Удаляем лишние пробелы и переносы строк
    cleaned = "\n".join(line.strip() for line in text.splitlines())
    fragments: List[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(start + chunk_size, length)
        fragment = cleaned[start:end]
        fragments.append(fragment)
        start += chunk_size - overlap
    return fragments


def chunk_documents(docs: Iterable[str], chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Разбивает каждый документ на фрагменты и возвращает единый список фрагментов.

    Args:
        docs: последовательность исходных документов в виде строк.
        chunk_size: максимальная длина одного фрагмента (в символах).
        overlap: количество символов перекрытия между соседними фрагментами.

    Returns:
        Список всех фрагментов.
    """
    all_chunks: List[str] = []
    for doc in docs:
        all_chunks.extend(split_text(doc, chunk_size=chunk_size, overlap=overlap))
    return all_chunks
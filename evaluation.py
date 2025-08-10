"""Модуль оценки качества RAG.

Оценка осуществляется на основе заранее размеченного файла (JSONL или CSV),
содержащего вопросы и ожидаемые ключевые слова.  Для каждого вопроса
вычисляется доля ответов, содержащих хотя бы одно ожидаемое слово,
а также среднее время получения ответа.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .retrieval import RAGPipeline


def _load_pairs(path: str) -> List[Tuple[str, List[str]]]:
    """Загружает пары (question, expected_keywords) из JSONL.

    Каждая строка файла должна быть JSON‑объектом с полями `question` и
    `expected_keywords` (список строк).
    """
    pairs: List[Tuple[str, List[str]]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            question = obj["question"]
            expected = obj.get("expected_keywords", [])
            if not isinstance(expected, list):
                expected = [expected]
            pairs.append((question, expected))
    return pairs


def evaluate_pairs(pipeline: RAGPipeline, pairs_path: str, k: int = 4) -> Dict[str, float]:
    """Оценивает RAG‑пайплайн на наборе вопросов.

    Args:
        pipeline: экземпляр `RAGPipeline`.
        pairs_path: путь к файлу с парами (JSONL).
        k: количество фрагментов, извлекаемых из базы (для метрики accuracy@k).

    Returns:
        Словарь с метриками: `accuracy` (доля успешных ответов) и
        `latency` (среднее время ответа в секундах).
    """
    pairs = _load_pairs(pairs_path)
    correct = 0
    total_time = 0.0
    for question, expected_keywords in pairs:
        start = time.perf_counter()
        answer, _ = pipeline.ask(question, k=k)
        elapsed = time.perf_counter() - start
        total_time += elapsed
        lower_answer = answer.lower() if answer else ""
        if any(keyword.lower() in lower_answer for keyword in expected_keywords):
            correct += 1
    accuracy = correct / len(pairs) if pairs else 0.0
    latency = total_time / len(pairs) if pairs else 0.0
    return {"accuracy": accuracy, "latency": latency}
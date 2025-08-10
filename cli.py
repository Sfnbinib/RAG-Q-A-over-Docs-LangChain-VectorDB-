"""CLI‑интерфейс для сервиса RAG Q&A.

Команды:
* `index` — загрузка и индексация документов.
* `ask` — задать вопрос.
* `evaluate` — оценка точности и времени ответа.

Для удобства используется библиотека `typer`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import typer
from rich import print
from rich.table import Table

from . import data_loader
from .embedding import get_embedding_model
from .evaluation import evaluate_pairs
from .retrieval import RAGPipeline
from .vector_db import (
    build_faiss_index,
    load_documents as load_doc_store,
    load_faiss_index,
    save_documents,
    save_faiss_index,
)

app = typer.Typer(help="CLI для RAG Q&A over Docs")


def _get_paths_from_globs(patterns: List[str]) -> List[str]:
    """Разворачивает шаблоны с помощью glob для получения списка файлов."""
    files: List[str] = []
    for pattern in patterns:
        matched = list(Path().glob(pattern))
        files.extend(str(p) for p in matched)
    return files


@app.command()
def index(
    docs: List[str] = typer.Argument(..., help="Список файлов или glob‑шаблонов для индексации"),
    chunk_size: int = typer.Option(500, help="Длина одного фрагмента"),
    overlap: int = typer.Option(50, help="Перекрытие между фрагментами"),
    index_path: str = typer.Option(None, help="Путь для сохранения индекса"),
    docs_store_path: str = typer.Option(None, help="Путь для сохранения документов"),
    model: Optional[str] = typer.Option(None, help="Модель эмбеддингов (openai|sentence-transformer)"),
) -> None:
    """Загружает документы, индексирует их и сохраняет индекс.

    Пример:

    ```bash
    python -m rag_qa_over_docs.cli index "data/*.pdf" --chunk-size 400 --overlap 50
    ```
    """
    # Разворачиваем шаблоны
    file_paths = _get_paths_from_globs(docs)
    if not file_paths:
        typer.echo("[bold red]Не найдено ни одного файла для индексации[/bold red]")
        raise typer.Exit(code=1)
    typer.echo(f"Найдено {len(file_paths)} файлов. Загрузка...")
    documents = data_loader.load_documents(file_paths)
    chunks = data_loader.chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
    typer.echo(f"Всего получено {len(chunks)} фрагментов. Получение эмбеддингов...")
    embedding_model = get_embedding_model(model)
    embeddings = embedding_model.embed_texts(chunks)
    typer.echo("Построение индекса FAISS...")
    index_instance = build_faiss_index(embeddings)
    # Сохраняем индекс и документы
    idx_path = index_path or os.getenv("INDEX_PATH", "data/index.faiss")
    docs_path = docs_store_path or os.getenv("DOCS_STORE_PATH", "data/docs.pkl")
    Path(idx_path).parent.mkdir(parents=True, exist_ok=True)
    Path(docs_path).parent.mkdir(parents=True, exist_ok=True)
    save_faiss_index(index_instance, idx_path)
    save_documents(chunks, docs_path)
    typer.echo(f"Индекс сохранён в {idx_path}")
    typer.echo(f"Документы сохранены в {docs_path}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Вопрос для поиска"),
    k: int = typer.Option(4, help="Количество фрагментов для извлечения"),
    index_path: str = typer.Option(None, help="Путь к файлу индекса"),
    docs_store_path: str = typer.Option(None, help="Путь к файлу с документами"),
    model: Optional[str] = typer.Option(None, help="Модель эмбеддингов (openai|sentence-transformer)"),
) -> None:
    """Отвечает на вопрос и выводит цитаты."""
    idx_path = index_path or os.getenv("INDEX_PATH", "data/index.faiss")
    docs_path = docs_store_path or os.getenv("DOCS_STORE_PATH", "data/docs.pkl")
    # Проверяем наличие файлов
    if not Path(idx_path).exists() or not Path(docs_path).exists():
        typer.echo("[bold red]Индекс или документы не найдены. Сначала выполните index.[/bold red]")
        raise typer.Exit(code=1)
    # Загружаем
    index_instance = load_faiss_index(idx_path)
    docs = load_doc_store(docs_path)
    embedding_model = get_embedding_model(model)
    pipeline = RAGPipeline(embedding_model, index_instance, docs)
    answer, citations = pipeline.ask(question, k=k)
    # Выводим результат
    print(f"[bold]Ответ:[/bold] {answer}\n")
    table = Table(title="Цитаты", show_header=True, header_style="bold magenta")
    table.add_column("Doc #")
    table.add_column("Сниппет")
    for doc_id, snippet in citations:
        table.add_row(str(doc_id), snippet.replace("\n", " ")[:200])
    print(table)


@app.command()
def evaluate(
    pairs_path: str = typer.Argument(..., help="Файл с парами (question, expected_keywords)"),
    k: int = typer.Option(4, help="Количество фрагментов для поиска"),
    index_path: str = typer.Option(None, help="Путь к файлу индекса"),
    docs_store_path: str = typer.Option(None, help="Путь к файлу с документами"),
    model: Optional[str] = typer.Option(None, help="Модель эмбеддингов (openai|sentence-transformer)"),
) -> None:
    """Оценивает работу пайплайна на наборе тестовых вопросов."""
    idx_path = index_path or os.getenv("INDEX_PATH", "data/index.faiss")
    docs_path = docs_store_path or os.getenv("DOCS_STORE_PATH", "data/docs.pkl")
    if not Path(idx_path).exists() or not Path(docs_path).exists():
        typer.echo("[bold red]Индекс или документы не найдены. Сначала выполните index.[/bold red]")
        raise typer.Exit(code=1)
    index_instance = load_faiss_index(idx_path)
    docs = load_doc_store(docs_path)
    embedding_model = get_embedding_model(model)
    pipeline = RAGPipeline(embedding_model, index_instance, docs)
    metrics = evaluate_pairs(pipeline, pairs_path, k=k)
    print("[bold green]Результаты оценки:[/bold green]")
    print(f"Accuracy@{k}: {metrics['accuracy']:.3f}")
    print(f"Средняя задержка: {metrics['latency']:.3f} сек")
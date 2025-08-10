# RAG Q&A over Docs

This repository contains a minimal **Retrieval‑Augmented Generation (RAG)** service that can answer questions about the documents you load into it.  The service reads your documents, converts them to vector embeddings, stores those embeddings in a local FAISS index and then retrieves the most relevant fragments when generating an answer.

## Features

- **Document ingestion:** load **PDF** and **Markdown** files and automatically extract their text.
- **Embedding and indexing:** turn text fragments into vector embeddings using a configurable model (OpenAI by default) and store them in a local `FAISS` vector store.  You can swap the embedding model for alternatives if needed.
- **Question answering with citations:** retrieve relevant fragments from the index and generate an answer via a language model (OpenAI ChatCompletion).  Each answer includes citations: the document number and a snippet of the quoted text.
- **FastAPI API:** expose a `POST /ask` endpoint that accepts a JSON query and returns an answer with citations.
- **CLI utility:** a command–line interface with commands `index`, `ask` and `evaluate` so you can test the system locally without running the API server.
- **Evaluation module:** compute simple metrics such as `accuracy@k` (fraction of answers containing the expected keywords) and `latency` (time taken to answer) over a set of pre‑annotated questions.

## Project structure

```
rag_qa_over_docs/
├── README.md               – Russian‑language overview
├── README_EN.md            – this English‑language overview
├── prompts.md              – notes and draft prompts for the AI
├── requirements.txt        – Python dependencies
├── .env.sample             – example environment configuration
└── src/
    ├── __init__.py         – package initialisation
    ├── main.py             – FastAPI application
    ├── cli.py              – command‑line interface
    ├── data_loader.py      – document loading and splitting
    ├── embedding.py        – embedding model interfaces and wrappers
    ├── vector_db.py        – FAISS vector database handling
    ├── retrieval.py        – combined RAG pipeline
    ├── generation.py       – answer generation via language model
    └── evaluation.py       – metrics calculation module
```

## Installation

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.sample` to `.env` and fill in the required environment variables.  At a minimum you should set:

- `OPENAI_API_KEY` – your OpenAI API key, used for both embeddings and answer generation (if you use the OpenAI model).
- `EMBEDDING_MODEL` – name of the embedding model (`openai` by default).  Extend this to your own models if desired.
- `INDEX_PATH` – path where the FAISS index file will be stored (e.g. `data/index.faiss`).
- `DOCS_STORE_PATH` – path where the serialized list of documents will be stored (e.g. `data/docs.pkl`).

## Usage

### Indexing documents

Use the CLI `index` command to load and index PDF or Markdown documents:

```bash
python -m rag_qa_over_docs.cli index --docs /path/to/docs/*.pdf
```

The command extracts the text, splits it into fragments, obtains embeddings and writes the index and document metadata to the locations configured in `.env`.

### Asking a question via CLI

Once your documents are indexed you can ask questions:

```bash
python -m rag_qa_over_docs.cli ask "Which algorithm is used for nearest neighbour search?"
```

The CLI prints the answer along with citations.

### Evaluating quality

For evaluation, each line of the pairs file should be a JSON object with two fields: `question` and `expected_keywords` (a list of strings).  Example:

```json
{"question": "What is FAISS?", "expected_keywords": ["FAISS"]}
```

Run the evaluation with:

```bash
python -m rag_qa_over_docs.cli evaluate --pairs eval_pairs.jsonl
```

The script prints a summary of the accuracy@k and latency metrics.

### FastAPI service

Start the local server with:

```bash
uvicorn rag_qa_over_docs.main:app --reload
```

The `/ask` endpoint accepts a JSON body with a `query` field and returns an answer and a list of citations.  Example request:

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"query": "Describe the principle of RAG"}'
```

## License

This project is provided “as is”.  You are free to use and modify the code as you wish.
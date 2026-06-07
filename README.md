# RAG-QA-System

A complete, production-ready Retrieval-Augmented Generation (RAG) based Question Answering System.

## Overview

This project allows users to upload documents (PDF, DOCX, TXT) and ask questions in natural language. The system retrieves relevant document chunks and uses an LLM to generate context-aware answers.

### Architecture

1.  **Frontend**: Streamlit application providing a chat UI and document upload functionality.
2.  **Backend**: FastAPI REST APIs handling uploads, chunking, and querying.
3.  **Vector DB**: ChromaDB for fast semantic search.
4.  **Embeddings**: Hugging Face `sentence-transformers/all-MiniLM-L6-v2`.
5.  **LLM Generation**: Hugging Face pipeline using `TinyLlama` (configurable via `.env`).

### What is RAG?
Retrieval-Augmented Generation (RAG) is a technique that grounds Large Language Models on external data. Instead of relying solely on the LLM's internal knowledge, we first *retrieve* relevant facts from a database (like ChromaDB), and then provide those facts in the prompt for the LLM to *generate* an answer.

### How Vector Search Works
Documents are split into smaller chunks. An Embedding Model converts these text chunks into high-dimensional numerical vectors. When you ask a question, the query is also converted to a vector. ChromaDB calculates the cosine similarity (or distance) between the query vector and document vectors to find the most conceptually similar chunks.

## Features
- **Multi-format Support**: PDF, DOCX, TXT
- **Hybrid Retrieval**: Combines semantic vector search with keyword-based BM25 search.
- **Conversational Memory**: Remembers context from previous questions in the session.
- **Source Citations**: UI displays exact retrieved context chunks.
- **Local LLMs**: Uses Hugging Face pipelines for complete data privacy (no external APIs required by default).

## Project Structure
```text
rag-qa-system/
│
├── app/                  # FastAPI Backend
│   ├── api/              # Route endpoints
│   ├── core/             # Configurations
│   ├── services/         # Document processing (chunking, loading)
│   ├── rag/              # Vector DB, Retriever, LLM chains
│   ├── utils/            # Helper functions
│   ├── models/           # Pydantic schemas
│   └── main.py           # Application entry point
│
├── frontend/             # Streamlit UI
├── chroma_db/            # Persistent vector storage
├── uploads/              # Temp upload storage
├── tests/                # Pytest unit tests
├── requirements.txt      
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
└── .env.example
```

## Setup & Run Instructions

### Prerequisites
- Docker & Docker Compose
- Or Python 3.10+ for local execution.

### Using Docker (Recommended)
1. Clone the repository.
2. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
3. Build and start the containers:
   ```bash
   docker-compose up --build
   ```
4. Access the UI at `http://localhost:8501`.

### Future Improvements
- Implement CrossEncoder reranking for higher retrieval precision.
- Add streaming responses via FastAPI `StreamingResponse`.
- Add metadata filtering by document topic or upload date.
- Integrate evaluation metrics (RAGAS, TruLens).

import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

class Settings(BaseSettings):
    app_name: str = "RAG QA System"
    debug: bool = True
    
    # RAG Settings
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Model Settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
    # Vector DB
    chroma_persist_directory: str = "./chroma_db"
    collection_name: str = "rag_documents"
    
    # API Limits
    max_upload_size_mb: int = 50
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()

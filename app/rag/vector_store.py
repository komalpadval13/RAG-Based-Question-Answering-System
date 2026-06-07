import os
from typing import List
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
from app.core.config import settings

class VectorStore:
    def __init__(self):
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={'device': 'cpu'},  # Default to CPU for embeddings to save resources
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Ensure persist directory exists
        os.makedirs(settings.chroma_persist_directory, exist_ok=True)
        
        # Initialize ChromaDB
        self.vector_store = Chroma(
            collection_name=settings.collection_name,
            embedding_function=self.embeddings,
            persist_directory=settings.chroma_persist_directory
        )

    def add_documents(self, documents: List[Document]):
        """Adds documents to the vector store."""
        if not documents:
            return
        
        self.vector_store.add_documents(documents)
        
    def get_retriever(self, k: int = 4):
        """Returns a vector store retriever."""
        return self.vector_store.as_retriever(search_kwargs={"k": k})

    def get_collection(self):
        """Gets underlying chroma collection for advanced querying if needed."""
        return self.vector_store._collection

import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from app.core.config import settings

class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            add_start_index=True,
        )

    def load_document(self, file_path: str) -> List[Document]:
        """Loads a document based on its file extension."""
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".docx":
            # For Docx2txtLoader, we need docx2txt installed, actually we specified python-docx in requirements.
            # langchain docx loader uses docx2txt package usually. Wait, I should add docx2txt to requirements.txt
            loader = Docx2txtLoader(file_path)
        elif ext == ".txt":
            loader = TextLoader(file_path, encoding='utf-8')
        else:
            raise ValueError(f"Unsupported file type: {ext}")
            
        return loader.load()

    def process_file(self, file_path: str, original_filename: str) -> List[Document]:
        """Loads, chunks, and adds metadata to a document."""
        # Load the document
        docs = self.load_document(file_path)
        
        # Split into chunks
        chunks = self.text_splitter.split_documents(docs)
        
        # Add original filename and chunk index to metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["source"] = original_filename
            chunk.metadata["chunk_id"] = i
            
        return chunks

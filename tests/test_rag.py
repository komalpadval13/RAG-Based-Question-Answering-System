import pytest
from app.services.document_processor import DocumentProcessor
from langchain.schema import Document

def test_document_processor():
    processor = DocumentProcessor()
    assert processor.text_splitter._chunk_size == 1000
    assert processor.text_splitter._chunk_overlap == 200

# Additional tests for VectorStore and Retriever can be added here

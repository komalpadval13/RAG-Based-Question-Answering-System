from typing import List, Optional
from langchain_core.documents import Document
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from app.rag.vector_store import VectorStore

class RAGRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        
        # We will keep an in-memory cache of documents for BM25 retriever
        # In a real large-scale system, you'd use a dedicated database (ElasticSearch/OpenSearch) for keyword search.
        self.documents = []
        self.bm25_retriever = None
        
        # Load existing documents from ChromaDB if any to populate BM25
        self._initialize_bm25()

    def _initialize_bm25(self):
        try:
            collection = self.vector_store.get_collection()
            results = collection.get()
            if results and results.get("documents"):
                self.documents = [
                    Document(page_content=doc, metadata=meta) 
                    for doc, meta in zip(results["documents"], results["metadatas"])
                ]
                if self.documents:
                    self.bm25_retriever = BM25Retriever.from_documents(self.documents)
        except Exception as e:
            print(f"Error initializing BM25: {e}")

    def update_bm25(self, new_docs: List[Document]):
        """Update BM25 retriever when new documents are added."""
        self.documents.extend(new_docs)
        if self.documents:
            self.bm25_retriever = BM25Retriever.from_documents(self.documents)

    def retrieve(self, query: str, top_k: int = 4, use_hybrid: bool = False) -> List[Document]:
        """
        Retrieve relevant documents.
        """
        vector_retriever = self.vector_store.get_retriever(k=top_k)
        
        if use_hybrid and self.bm25_retriever:
            self.bm25_retriever.k = top_k
            # Combine both retrievers using EnsembleRetriever
            ensemble_retriever = EnsembleRetriever(
                retrievers=[self.bm25_retriever, vector_retriever],
                weights=[0.3, 0.7] # Prioritize vector search slightly
            )
            docs = ensemble_retriever.invoke(query)
            
            # Simple manual reranking or returning top k from ensemble
            # (EnsembleRetriever handles basic reciprocal rank fusion)
            return docs[:top_k]
        else:
            return vector_retriever.invoke(query)

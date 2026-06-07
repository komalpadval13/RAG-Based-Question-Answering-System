import os
from typing import List
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from app.models.schemas import UploadResponse, QueryRequest, QueryResponse, HealthResponse, DocumentInfo
from app.services.document_processor import DocumentProcessor
from app.rag.vector_store import VectorStore
from app.rag.retriever import RAGRetriever
from app.rag.llm_chain import LLMChain
from app.core.config import settings
from app.utils.helpers import save_upload_file, cleanup_file

router = APIRouter()

# Initialize components
doc_processor = DocumentProcessor()
vector_store = VectorStore()
retriever = RAGRetriever(vector_store)
llm_chain = LLMChain(retriever)

@router.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(status="ok", version="1.0.0")

@router.post("/upload", response_model=UploadResponse)
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...)
):
    docs_info = []
    
    for file in files:
        # Validate file extension
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in [".pdf", ".docx", ".txt"]:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")
            
        # Save file temporarily
        temp_path = save_upload_file(file, "uploads")
        
        try:
            # Process and chunk document
            chunks = doc_processor.process_file(temp_path, file.filename)
            
            # Store in vector db
            vector_store.add_documents(chunks)
            
            # Update in-memory BM25 index for hybrid search
            retriever.update_bm25(chunks)
            
            docs_info.append(
                DocumentInfo(
                    id=file.filename,
                    filename=file.filename,
                    num_chunks=len(chunks)
                )
            )
            
        except Exception as e:
            # Cleanup on failure too
            cleanup_file(temp_path)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            # Cleanup temp file in background
            background_tasks.add_task(cleanup_file, temp_path)
            
    return UploadResponse(message="Documents uploaded and processed successfully", documents=docs_info)

@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    try:
        response = llm_chain.generate_response(
            query=request.query,
            session_id=request.session_id,
            top_k=request.top_k,
            use_hybrid=request.use_hybrid_search
        )
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

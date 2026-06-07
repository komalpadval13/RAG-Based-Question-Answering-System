from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class DocumentInfo(BaseModel):
    id: str
    filename: str
    num_chunks: int

class UploadResponse(BaseModel):
    message: str
    documents: List[DocumentInfo]

class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    top_k: int = 4
    use_hybrid_search: bool = False

class SourceNode(BaseModel):
    content: str
    metadata: Dict[str, Any]
    score: float

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceNode]
    session_id: str

class HealthResponse(BaseModel):
    status: str
    version: str

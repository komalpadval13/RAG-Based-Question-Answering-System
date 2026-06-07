import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from app.rag.retriever import RAGRetriever
from app.models.schemas import QueryResponse, SourceNode
from app.core.config import settings
import uuid
import time

class LLMChain:
    def __init__(self, retriever: RAGRetriever):
        self.retriever = retriever
        self.chat_history = {} # In-memory store: session_id -> list of (user, assistant) tuples
        
        print(f"Loading LLM: {settings.llm_model}...")
        
        # Depending on hardware, we might want to load in 8-bit or CPU.
        # Defaulting to a safe CPU/GPU setup.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.tokenizer = AutoTokenizer.from_pretrained(settings.llm_model)
        
        # Load model with some optimizations if available, but keep it basic for compatibility
        self.model = AutoModelForCausalLM.from_pretrained(
            settings.llm_model,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True
        ).to(device)
        
        pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=256,
            temperature=0.1, # Low temp for factual answers
            do_sample=True,
            top_p=0.95,
            repetition_penalty=1.15
        )
        
        self.llm = HuggingFacePipeline(pipeline=pipe)
        
        # Prompt template
        self.prompt_template = """<|system|>
You are a helpful AI assistant. Use the following context to answer the user's question.
If the answer is not contained in the context, say "I don't know". Do NOT hallucinate.
Context:
{context}

Chat History:
{chat_history}
</s>
<|user|>
{query}</s>
<|assistant|>
"""
        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["context", "chat_history", "query"]
        )

    def _format_chat_history(self, session_id: str) -> str:
        history = self.chat_history.get(session_id, [])
        formatted = ""
        # Keep last 3 turns to fit in context window
        for user_msg, ai_msg in history[-3:]:
            formatted += f"User: {user_msg}\nAssistant: {ai_msg}\n"
        return formatted

    def generate_response(self, query: str, session_id: str = None, top_k: int = 4, use_hybrid: bool = False) -> QueryResponse:
        if not session_id:
            session_id = str(uuid.uuid4())
            
        # Retrieve context
        docs = self.retriever.retrieve(query, top_k=top_k, use_hybrid=use_hybrid)
        
        context = "\n\n".join([doc.page_content for doc in docs])
        chat_history_str = self._format_chat_history(session_id)
        
        # Build prompt
        formatted_prompt = self.prompt.format(
            context=context,
            chat_history=chat_history_str,
            query=query
        )
        
        # Generate answer
        answer = self.llm.invoke(formatted_prompt)
        
        # Clean up output (Hugging Face pipeline sometimes includes prompt)
        if "<|assistant|>" in answer:
            answer = answer.split("<|assistant|>")[-1].strip()
        else:
            answer = answer.replace(formatted_prompt, "").strip()
            
        # Update history
        if session_id not in self.chat_history:
            self.chat_history[session_id] = []
        self.chat_history[session_id].append((query, answer))
        
        # Format sources
        sources = [
            SourceNode(
                content=doc.page_content,
                metadata=doc.metadata,
                score=0.0 # Score requires reranking logic we can enhance later
            ) for doc in docs
        ]
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            session_id=session_id
        )

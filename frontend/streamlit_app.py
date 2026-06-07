import streamlit as st
import requests
import os
from dotenv import load_dotenv

# Load env variables
load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG QA System", page_icon="🤖", layout="wide")

st.title("🤖 RAG Question Answering System")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "use_hybrid" not in st.session_state:
    st.session_state.use_hybrid = False

# Sidebar for configuration and upload
with st.sidebar:
    st.header("Settings")
    st.session_state.use_hybrid = st.checkbox("Enable Hybrid Search (Vector + BM25)", value=False)
    
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, or TXT files", 
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )
    
    if st.button("Process Documents") and uploaded_files:
        with st.spinner("Uploading and processing..."):
            files_to_upload = [
                ("files", (file.name, file.getvalue(), file.type)) 
                for file in uploaded_files
            ]
            try:
                response = requests.post(f"{BACKEND_URL}/api/upload", files=files_to_upload)
                if response.status_code == 200:
                    data = response.json()
                    st.success(f"Successfully processed {len(data['documents'])} documents!")
                else:
                    st.error(f"Error: {response.text}")
            except Exception as e:
                st.error(f"Connection error: {e}")

# Main Chat Interface
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("View Sources"):
                for idx, source in enumerate(message["sources"]):
                    st.markdown(f"**Source {idx+1} ({source['metadata'].get('source', 'Unknown')} - Chunk {source['metadata'].get('chunk_id', 'N/A')}):**")
                    st.info(source["content"])

if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            payload = {
                "query": prompt,
                "session_id": st.session_state.session_id,
                "use_hybrid_search": st.session_state.use_hybrid
            }
            try:
                response = requests.post(f"{BACKEND_URL}/api/query", json=payload)
                if response.status_code == 200:
                    data = response.json()
                    answer = data["answer"]
                    sources = data["sources"]
                    st.session_state.session_id = data["session_id"]
                    
                    st.markdown(answer)
                    if sources:
                        with st.expander("View Sources"):
                            for idx, source in enumerate(sources):
                                st.markdown(f"**Source {idx+1} ({source['metadata'].get('source', 'Unknown')} - Chunk {source['metadata'].get('chunk_id', 'N/A')}):**")
                                st.info(source["content"])
                                
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "sources": sources
                    })
                else:
                    st.error(f"Error: {response.text}")
            except Exception as e:
                st.error(f"Connection error: {e}")

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
import time
import os

# Initialize the API app
app = FastAPI(title="Clinical AI Assistant API")

# Auto-redirect to /docs for a professional interface
@app.get("/", include_in_schema=False)
async def redirect_to_docs():
    return RedirectResponse(url="/docs")

# Global variables for models
vector_store = None
rag_chain = None
retriever = None

# Startup logic: Runs once to load models into GPU/RAM
@app.on_event("startup")
async def load_models():
    global vector_store, rag_chain, retriever
    print("Starting up server and loading AI models into memory...")
    
    # 1. Load Local Encoder (Using relative path for Docker)
    # Ensure 'local_bio_encoder' folder is inside your project directory
    local_model_path = "./local_bio_encoder" 
    embeddings = HuggingFaceEmbeddings(
        model_name=local_model_path, 
        model_kwargs={'device': 'cpu'}
    )
    
    # 2. Load FAISS Database (Using relative path for Docker)
    # Ensure 'offline_clinical_faiss_index' folder is inside your project directory
    vector_store = FAISS.load_local(
        "./offline_clinical_faiss_index", 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 8})
    
    # 3. Load Local LLM (Connecting to Ollama on the Windows Host)
    # 'host.docker.internal' allows the container to talk to your computer's services
    llm = OllamaLLM(
        model="llama3", 
        base_url="http://host.docker.internal:11434"
    )
    
    # 4. Build Modern RAG Pipeline (LCEL)
    prompt_template = """Use the following pieces of clinical context to answer the question at the end. 
    Context: {context}
    Question: {question}
    Answer:"""
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    rag_chain = prompt | llm
    
    print("✅ Models loaded! API is ready to accept requests.")

# Define the format of the incoming JSON data
class QueryRequest(BaseModel):
    question: str

# THE SINGLE API ENDPOINT
@app.post("/api/ask")
async def ask_clinical_assistant(request: QueryRequest):
    # --- PHASE 1: RETRIEVAL ---
    retrieval_start = time.time()
    
    # Find relevant chunks in FAISS
    retrieved_docs = retriever.invoke(request.question)
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    # This matches your resume claim of ~150-250ms!
    retrieval_latency = round((time.time() - retrieval_start) * 1000, 2) 
    
    # --- PHASE 2: GENERATION ---
    # The LLM reads the context and answers
    response = rag_chain.invoke({"context": context_text, "question": request.question})
    
    total_latency = round((time.time() - retrieval_start) * 1000, 2)
    
    # Return everything in a clean JSON format
    return {
        "question": request.question,
        "answer": response,
        "retrieval_latency_ms": retrieval_latency,
        "total_latency_ms": total_latency,
        "sources_retrieved": len(retrieved_docs)
    }

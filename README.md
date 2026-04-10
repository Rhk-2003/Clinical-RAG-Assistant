# 🩺 Clinical AI Assistant (RAG Pipeline)

An enterprise-grade Retrieval-Augmented Generation (RAG) backend API built to assist clinical decision-making. This system ingests unstructured medical notes and uses semantic vector search to provide highly relevant context to a locally hosted LLM (Llama 3), answering complex medical queries with citations.

---

## 🚀 Key Performance Metrics

| Metric | Value |
|---|---|
| Semantic Retrieval Latency | ~106ms *(averaged across test suite)* |
| Top-5 Retrieval Accuracy | >85% |
| Data Scale | ~5,000 unstructured clinical notes & consultation reports embedded and indexed |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | FastAPI, Python 3.11 |
| **AI / ML** | LangChain, HuggingFace (PubMedBERT), Ollama (Llama 3) |
| **Vector Database** | FAISS (Facebook AI Similarity Search) |
| **Deployment** | Docker, Containerized Host-to-GPU Routing |

---

## 🏗️ Architecture Flow

```
Client Request
     │
     ▼
FastAPI Endpoint
     │
     ▼
Semantic Encoding (PubMedBERT)
     │
     ▼
Vector Search — FAISS (top k=8 notes)
     │
     ▼
LLM Synthesis — Llama 3 via Ollama
     │
     ▼
Structured JSON Response
```

1. **Client Request** — User sends a natural language medical query to the FastAPI endpoint.
2. **Semantic Encoding** — The query is embedded via a local instance of PubMedBERT, optimized for medical terminology.
3. **Vector Search** — FAISS retrieves the top `k=8` most semantically relevant clinical notes from the offline index.
4. **LLM Synthesis** — The retrieved context and original query are passed to a local Llama 3 model via Ollama.
5. **Response** — The system returns a structured JSON payload containing the synthesized medical plan and precise latency metrics.

---

## ⚡ Quick Start (Dockerized)

This application is fully containerized. It is configured to run the FastAPI server and Vector DB inside the container, while routing heavy LLM inference to your host machine's GPU via Ollama.

### 1. Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
- [Ollama](https://ollama.com/) installed on the host machine with the `llama3` model pulled:

```bash
ollama run llama3
```

### 2. Build the Image

```bash
docker build -t clinical-ai-assistant .
```

### 3. Run the Container

> **Note:** The `--add-host` flag is required for the container to access the host's local Ollama instance.

```bash
docker run -p 8000:8000 --add-host=host.docker.internal:host-gateway clinical-ai-assistant
```

### 4. Access the API Dashboard

Navigate to **[http://localhost:8000](http://localhost:8000)** in your browser to access the interactive Swagger UI and test the `/api/ask` endpoint.

---

## 📡 API Reference

### `POST /api/ask`

**Request Body (JSON):**

```json
{
  "question": "A 23-year-old female presents with allergies that she says are worse than when she lived in Seattle. What medications has she tried in the past, and what is the new recommended plan?"
}
```

**Response (JSON):**

```json
{
  "question": "A 23-year-old female presents with allergies...",
  "answer": "Based on the provided clinical context, the patient has tried Claritin, Zyrtec, and Allegra. The recommended plan includes switching to a prescription nasal spray and combination therapy...",
  "retrieval_latency_ms": 31.40,
  "total_latency_ms": 14502.12,
  "sources_retrieved": 8
}
```

---

## 📊 Evaluation

To run the automated accuracy and latency benchmarking suite:

```bash
python evaluate.py
```

Evaluates the FAISS index against a suite of clinical test cases, verifying that the target medical record appears in the top-5 semantic search results.

# LangGraph RAG Assistant with MCP, Langfuse and LLM Evaluation

A production-oriented Retrieval-Augmented Generation system built with LangGraph, FastAPI, Ollama, ChromaDB, MCP, Langfuse, Docker and DeepEval.

The project demonstrates how to build reliable infrastructure around a local LLM: document ingestion, semantic retrieval, intelligent routing, grounded generation, citations, observability, evaluation and service-to-service integration.

## Key Features

* LangGraph workflow with conditional routing
* Structured LLM-based query classification
* General knowledge and document-grounded response routes
* PDF and TXT document ingestion
* Semantic retrieval with Ollama embeddings and ChromaDB
* Relevance threshold and grounded response status
* Page-level citations for PDF documents
* Duplicate-document detection using SHA-256 hashes
* Document listing and deletion endpoints
* MCP server with reusable document tools
* FastAPI-to-MCP service integration
* Shared persistent ChromaDB storage
* Langfuse tracing and observability
* Deterministic regression evaluation
* DeepEval LLM-as-a-Judge evaluation
* Docker Compose deployment
* Unit tests, Ruff checks and GitLab CI

## Architecture

```mermaid
flowchart TD
    U[User] --> API[FastAPI API]

    API --> LG[LangGraph Agent]

    LG --> ROUTER[Structured LLM Router]

    ROUTER -->|General query| GENERAL[General Answer Node]
    ROUTER -->|Document query| RETRIEVE[Retrieval Node]

    RETRIEVE --> MCPCLIENT[MCP Client]
    MCPCLIENT --> MCPSERVER[MCP Document Tools Service]

    MCPSERVER --> EMB[Ollama Embeddings]
    MCPSERVER --> CHROMA[(ChromaDB)]

    RETRIEVE --> CONTEXT[Context Construction]
    CONTEXT --> RAG[RAG Generation Node]

    GENERAL --> LLM[Ollama Qwen 2.5]
    RAG --> LLM

    LG --> RESPONSE[Grounded API Response]

    LG -. Traces .-> LANGFUSE[Langfuse]
    RESPONSE -. Evaluation .-> EVAL[Deterministic Harness + DeepEval]
```

## Agent Workflow

The LangGraph agent uses a structured LLM router to determine whether a user query requires document retrieval.

### General route

Used for questions that do not depend on indexed documents.

```text
Query
→ LLM Router
→ General Answer Node
→ Ollama
→ Response
```

### Document route

Used for questions about uploaded files, internal policies, reports, research results or dissertations.

```text
Query
→ LLM Router
→ MCP Retrieval Tool
→ ChromaDB
→ Context Construction
→ Grounded Answer
→ Citation
```

If no sufficiently relevant context is found, the assistant refuses to invent an answer.

## MCP Tools

The MCP service exposes reusable document tools through Streamable HTTP.

### `search_indexed_documents`

Searches indexed document chunks using semantic similarity.

Input:

```json
{
  "query": "How many remote work days are allowed?",
  "top_k": 3
}
```

### `list_documents`

Returns all documents currently stored in the vector database.

### `get_document_metadata`

Returns metadata for one indexed document using its SHA-256 hash.

During Docker deployment, the API accesses the MCP service through the internal Compose network:

```text
http://mcp:8001/mcp
```

The MCP service is separated from the main API and uses the same persistent ChromaDB volume.

## Technology Stack

| Area                | Technologies                           |
| ------------------- | -------------------------------------- |
| Language            | Python 3.12                            |
| API                 | FastAPI, Uvicorn                       |
| Agent orchestration | LangGraph, LangChain                   |
| LLM                 | Ollama, Qwen 2.5                       |
| Embeddings          | `nomic-embed-text`                     |
| Vector storage      | ChromaDB                               |
| Tool protocol       | Model Context Protocol                 |
| Observability       | Langfuse                               |
| Evaluation          | DeepEval, custom deterministic harness |
| Testing             | Pytest, pytest-asyncio, HTTPX          |
| Quality             | Ruff                                   |
| Deployment          | Docker, Docker Compose                 |
| CI                  | GitLab CI                              |

## Project Structure

```text
app/
├── agent/
│   ├── graph.py
│   ├── state.py
│   └── nodes/
│       ├── classify.py
│       ├── retrieve.py
│       └── generate.py
├── api/
│   └── routes.py
├── core/
│   └── config.py
├── llm/
│   ├── client.py
│   └── embeddings.py
├── mcp/
│   ├── client.py
│   └── server.py
├── observability/
│   └── langfuse.py
├── retrieval/
│   ├── documents.py
│   ├── ingestion.py
│   ├── service.py
│   └── vector_store.py
├── schemas/
│   └── chat.py
└── main.py

evaluation/
├── datasets/
│   └── rag_cases.json
├── run_eval.py
└── run_llm_judge.py

tests/
├── test_generation.py
├── test_health.py
├── test_mcp_retrieval.py
├── test_retrieval.py
└── test_routing.py

scripts/
├── check.sh
├── evaluate.sh
└── llm_evaluate.sh
```

## Requirements

* Python 3.12
* Docker Desktop with WSL integration
* Ollama
* Qwen 2.5 3B
* Qwen 2.5 7B for LLM-as-a-Judge
* `nomic-embed-text`

Install the Ollama models:

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

Verify:

```bash
ollama list
```

## Local Setup

Clone the repository:

```bash
git clone <repository-url>
cd ragflow_ai_assistant
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Create the environment file:

```bash
cp .env.example .env
```

Run the application:

```bash
uvicorn app.main:app --reload
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

## Docker Deployment

Create a local Docker environment file:

```bash
cat > .env.docker <<'EOF'
OLLAMA_BASE_URL=http://host.docker.internal:11434

MCP_ENABLED=true
MCP_SERVER_URL=http://mcp:8001/mcp
MCP_TIMEOUT_SECONDS=30

LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=https://cloud.langfuse.com
EOF
```

Never commit `.env.docker`.

Start the stack:

```bash
docker compose --env-file .env.docker up -d --build
```

Check services:

```bash
docker compose --env-file .env.docker ps
```

Expected services:

```text
langgraph-rag-api
langgraph-rag-mcp
```

The API is available at:

```text
http://127.0.0.1:8000
```

## API Examples

### Health check

```bash
curl http://127.0.0.1:8000/health
```

### Upload a document

```bash
curl -X POST http://127.0.0.1:8000/documents/upload \
  -F "file=@sample_docs/company_policy.txt"
```

### List documents

```bash
curl http://127.0.0.1:8000/documents
```

### General question

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the capital of Japan?"}'
```

Example response:

```json
{
  "answer": "The capital of Japan is Tokyo.",
  "route": "general",
  "sources": [],
  "grounded": false,
  "retrieval_status": null
}
```

### Document-grounded question

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"According to the company policy, how many remote work days are allowed?"}'
```

Example response:

```json
{
  "answer": "According to the company policy, employees may work remotely up to two days per week. [Source: company_policy.txt]",
  "route": "document",
  "sources": [
    {
      "filename": "company_policy.txt",
      "chunk_index": 0,
      "page": null,
      "score": 0.81
    }
  ],
  "grounded": true,
  "retrieval_status": "relevant_context_found_via_mcp"
}
```

## Document Management

The application calculates a SHA-256 hash for every uploaded file.

Uploading the same document again does not duplicate chunks:

```json
{
  "chunks_inserted": 0,
  "message": "This document is already indexed. Skipping."
}
```

Delete a document:

```bash
curl -X DELETE \
  http://127.0.0.1:8000/documents/<file-hash>
```

## Observability

Langfuse is integrated through a LangChain callback handler.

Each chat request creates a trace containing operations such as:

* `rag-chat-request`
* `classify_query`
* `route_query`
* `retrieve_documents`
* `generate_general_answer`
* `generate_rag_answer`
* Ollama calls
* structured output parsing

Langfuse records:

* latency
* model calls
* routing decisions
* nested LangGraph execution
* failures
* metadata and tags

Do not commit Langfuse API keys.

## Evaluation

The project includes two complementary evaluation layers.

### Deterministic evaluation

```bash
./scripts/evaluate.sh
```

Metrics:

* route accuracy
* grounded accuracy
* document hit rate
* required keyword accuracy
* response latency

Current evaluation result:

```text
Total cases: 5
Passed cases: 5
Pass rate: 1.0
Route accuracy: 1.0
Grounded accuracy: 1.0
Document hit rate: 1.0
Answer keyword accuracy: 1.0
```

### LLM-as-a-Judge

DeepEval uses Qwen 2.5 7B as an independent local judge.

```bash
./scripts/llm_evaluate.sh --allow-failures
```

Current result:

```text
Total cases: 5
Passed cases: 5
Average score: 0.92
Threshold: 0.70
Judge model: qwen2.5:7b
```

The deterministic evaluation remains the strict regression gate. LLM-based evaluation is used as an additional semantic quality signal.

## Testing and Code Quality

Run all unit tests and quality checks:

```bash
./scripts/check.sh
```

The script runs:

```text
Ruff lint
Ruff format check
Python compile check
Pytest
```

Current unit test result:

```text
7 passed
```

## CI Pipeline

The GitLab CI pipeline runs:

```text
Ruff lint
Ruff formatting check
Python compilation
Pytest
```

The tests mock external LLM and retrieval calls where appropriate, allowing CI to run without a GPU or a live Ollama server.

## Reliability Decisions

Several reliability mechanisms are implemented:

* structured routing instead of keyword-only routing
* minimum retrieval relevance threshold
* explicit grounded status
* refusal when relevant context is unavailable
* page citations only when page metadata exists
* duplicate-document protection
* persistent vector storage
* document management endpoints
* isolated MCP retrieval service
* MCP service health checks
* graceful handling of MCP failures
* deterministic regression evaluation
* independent LLM-as-a-Judge evaluation
* Langfuse tracing

## Security Notes

Never commit:

* `.env`
* `.env.docker`
* Langfuse secret keys
* private documents
* internal URLs or access tokens

Verify that no secret is tracked:

```bash
git grep -n "sk-lf-" || echo "No Langfuse secret keys found"
```

## Future Improvements

* Hybrid dense and sparse retrieval
* Cross-encoder reranking
* Query rewriting
* Context compression
* Conversation memory
* Role-based document access
* PostgreSQL document metadata storage
* Kubernetes deployment
* ArgoCD GitOps deployment
* Ray Serve or vLLM inference backend
* Larger automated evaluation dataset
* RAGAS faithfulness and context precision metrics
* Prometheus and Grafana monitoring
* MCP authentication and authorization

## License

This project is intended for educational and portfolio purposes.

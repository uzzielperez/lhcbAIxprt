# RAG API Documentation

FastAPI wrapper for the RAG system that allows programmatic access from Cursor or other tools.

## Installation

```bash
pip install -r requirements_api.txt
```

## Configuration

Set environment variables for API keys:

```bash
export GROQ_API_KEY="your_groq_api_key"
export OPENAI_API_KEY="your_openai_api_key"  # Optional
export ANTHROPIC_API_KEY="your_anthropic_api_key"  # Optional
export HUGGINGFACE_API_KEY="your_huggingface_api_key"  # Optional
```

## Running the API

```bash
python rag_api.py
```

Or with custom port:

```bash
RAG_API_PORT=8080 python rag_api.py
```

The API will be available at:
- **API**: http://localhost:8000
- **Docs**: http://localhost:8000/docs
- **Health**: http://localhost:8000/

## API Endpoints

### 1. Health Check

```bash
GET /
```

Check if the RAG system is initialized and ready.

### 2. Text Query

```bash
POST /query
```

Process a text query using the RAG system.

**Request Body:**
```json
{
  "query": "What is the branching ratio?",
  "model": "llama-3.1-8b-instant",
  "use_memory": true,
  "enable_react": false,
  "enable_refinement": false
}
```

**Response:**
```json
{
  "response": "The branching ratio is...",
  "sources": ["document1.pdf", "document2.pdf"],
  "ace_metrics": {
    "knowledge_graph_size": 50,
    "confidence": 0.85
  },
  "execution_time": 2.5,
  "model_used": "llama-3.1-8b-instant"
}
```

### 3. Vision Query

```bash
POST /vision
```

Process a query with an image.

**Request Body:**
```json
{
  "query": "What is shown in this image?",
  "image_base64": "base64_encoded_image_string",
  "image_filename": "image.jpg",
  "model": "gpt-4o-mini",
  "use_memory": true,
  "enable_refinement": false
}
```

### 4. Upload Document

```bash
POST /upload
```

Upload a document to the RAG system.

**Form Data:**
- `file`: The document file (PDF, TXT, HTML, Markdown)

**Response:**
```json
{
  "success": true,
  "filename": "document.pdf",
  "message": "Document 'document.pdf' uploaded successfully",
  "document_count": 5
}
```

### 5. Get Knowledge Graph

```bash
GET /knowledge-graph
```

Get information about the knowledge graph.

**Response:**
```json
{
  "total_nodes": 50,
  "categories": ["expert_knowledge", "context", "visual"],
  "top_nodes": [...]
}
```

### 6. Clear Knowledge Graph

```bash
DELETE /knowledge-graph
```

Clear the knowledge graph.

### 7. List Documents

```bash
GET /documents
```

List all uploaded documents.

### 8. Clear Documents

```bash
DELETE /documents
```

Clear all documents.

## Usage from Cursor

### Using curl

```bash
# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the branching ratio?",
    "enable_react": true
  }'

# Upload document
curl -X POST http://localhost:8000/upload \
  -F "file=@document.pdf"
```

### Using Python

```python
import requests
import base64

# Query
response = requests.post(
    "http://localhost:8000/query",
    json={
        "query": "What is the branching ratio?",
        "enable_react": True,
        "enable_refinement": True
    }
)
result = response.json()
print(result["response"])

# Upload document
with open("document.pdf", "rb") as f:
    files = {"file": f}
    response = requests.post("http://localhost:8000/upload", files=files)
    print(response.json())

# Vision query
with open("image.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()
    response = requests.post(
        "http://localhost:8000/vision",
        json={
            "query": "What is in this image?",
            "image_base64": image_b64,
            "image_filename": "image.jpg"
        }
    )
    print(response.json()["response"])
```

### Using JavaScript/TypeScript

```typescript
// Query
const response = await fetch('http://localhost:8000/query', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    query: 'What is the branching ratio?',
    enable_react: true
  })
});
const result = await response.json();
console.log(result.response);
```

## Features

- **Text Queries**: Standard RAG queries with ACE framework
- **Vision Queries**: Image analysis with vision models
- **Sequential RAG Agent**: Enable ReAct-style iterative search
- **Response Refinement**: Iterative response improvement
- **Document Management**: Upload, list, and clear documents
- **Knowledge Graph**: View and manage the knowledge graph
- **Memory**: Conversation memory across queries
- **CORS Enabled**: Works from browser-based tools like Cursor

## Interactive API Documentation

Visit http://localhost:8000/docs for interactive Swagger UI documentation where you can test all endpoints directly.


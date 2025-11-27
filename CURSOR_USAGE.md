# Using RAG System from Cursor

This guide shows you how to call the RAG system from Cursor IDE.

## Setup

### 1. Start the RAG API Server

In a terminal, start the server:

```bash
cd /Users/uzzielperez/Desktop/phanalysis-rag
export GROQ_API_KEY="your_groq_api_key"
python rag_api.py
```

The server will run on `http://localhost:8000`

### 2. Use the Client in Cursor

## Method 1: Using the Helper Client (Recommended)

Import the client in your Python code:

```python
from cursor_rag_client import query_rag, upload_document, get_knowledge_graph

# Query the RAG system
result = query_rag(
    "What is the branching ratio?",
    enable_react=True,  # Use Sequential RAG Agent
    enable_refinement=True  # Use response refinement
)

print(result["response"])
print(f"Sources: {result['sources']}")
print(f"Execution time: {result['execution_time']:.2f}s")
```

## Method 2: Direct HTTP Requests

```python
import requests

# Query
response = requests.post(
    "http://localhost:8000/query",
    json={
        "query": "What is the branching ratio?",
        "enable_react": True,
        "enable_refinement": False
    }
)
result = response.json()
print(result["response"])
```

## Method 3: Using Cursor's Chat

You can also ask Cursor to use the RAG system:

```
"Use the RAG API to answer: What is the branching ratio measured in this paper?"
```

Then Cursor can write code to call the API.

## Examples

### Example 1: Simple Query

```python
from cursor_rag_client import query_rag

# Simple query
result = query_rag("What is the branching ratio?")
print(result["response"])
```

### Example 2: Query with ReAct Agent

```python
from cursor_rag_client import query_rag

# Query with Sequential RAG Agent (iterative search)
result = query_rag(
    "What is the branching ratio measured by this paper?",
    enable_react=True,  # Enable ReAct agent
    enable_refinement=True  # Enable refinement
)

print("Response:", result["response"])
print("Sources:", result["sources"])
print("ACE Metrics:", result["ace_metrics"])
```

### Example 3: Upload Document

```python
from cursor_rag_client import upload_document

# Upload a document
result = upload_document("path/to/your/document.pdf")
print(f"Uploaded: {result['filename']}")
print(f"Total documents: {result['document_count']}")
```

### Example 4: Vision Query

```python
from cursor_rag_client import query_rag_vision

# Query with an image
result = query_rag_vision(
    "What is shown in this image?",
    "path/to/image.jpg"
)
print(result["response"])
```

### Example 5: Get Knowledge Graph Info

```python
from cursor_rag_client import get_knowledge_graph

# Get knowledge graph stats
kg = get_knowledge_graph()
print(f"Total nodes: {kg['total_nodes']}")
print(f"Categories: {kg['categories']}")
```

## Advanced Usage

### Custom API URL

If your server runs on a different port:

```python
from cursor_rag_client import query_rag

result = query_rag(
    "Your query",
    api_url="http://localhost:8080"  # Custom port
)
```

### Error Handling

```python
from cursor_rag_client import query_rag

try:
    result = query_rag("Your query")
    print(result["response"])
except ConnectionError as e:
    print(f"Server not running: {e}")
except RuntimeError as e:
    print(f"API error: {e}")
```

## Integration with Cursor Chat

You can use Cursor's chat to interact with the RAG system:

1. **Ask Cursor to query the RAG:**
   ```
   "Query the RAG system: What is the branching ratio?"
   ```

2. **Ask Cursor to upload documents:**
   ```
   "Upload document.pdf to the RAG system"
   ```

3. **Ask Cursor to analyze code with RAG:**
   ```
   "Use the RAG system to help me understand this physics analysis code"
   ```

## Tips

1. **Keep the server running**: The API server must be running for Cursor to call it
2. **Use ReAct for complex queries**: Enable `enable_react=True` for multi-step reasoning
3. **Use refinement for better answers**: Enable `enable_refinement=True` for iterative improvement
4. **Check server status**: Visit http://localhost:8000/docs to see API documentation

## Troubleshooting

- **Connection refused**: Make sure `python rag_api.py` is running
- **API key error**: Export `GROQ_API_KEY` before starting the server
- **Import error**: Make sure `cursor_rag_client.py` is in your Python path


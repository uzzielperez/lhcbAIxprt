# Starting the RAG API Server

## Quick Start

### 1. Install Dependencies

```bash
cd /Users/uzzielperez/Desktop/phanalysis-rag
pip install -r requirements_api.txt
```

### 2. Set Environment Variables

```bash
export GROQ_API_KEY="your_groq_api_key_here"
```

Optional (for vision models):
```bash
export OPENAI_API_KEY="your_openai_key"
export ANTHROPIC_API_KEY="your_anthropic_key"
export HUGGINGFACE_API_KEY="your_hf_key"
```

### 3. Start the Server

**Option A: Using the startup script**
```bash
chmod +x start_api.sh
./start_api.sh
```

**Option B: Direct Python command**
```bash
python rag_api.py
```

**Option C: With custom port**
```bash
RAG_API_PORT=8080 python rag_api.py
```

### 4. Test the API

**Option A: Using the test script**
```bash
chmod +x quick_test_api.sh
./quick_test_api.sh
```

**Option B: Using Python test script**
```bash
python test_api.py
```

**Option C: Using curl**
```bash
# Health check
curl http://localhost:8000/

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the branching ratio?", "enable_react": false}'
```

**Option D: Interactive docs**
Open your browser and visit:
```
http://localhost:8000/docs
```

## API Endpoints

- `GET /` - Health check
- `POST /query` - Text query
- `POST /vision` - Vision query (image + text)
- `POST /upload` - Upload document
- `GET /documents` - List documents
- `DELETE /documents` - Clear documents
- `GET /knowledge-graph` - Get knowledge graph info
- `DELETE /knowledge-graph` - Clear knowledge graph

## Example Usage

### Python
```python
import requests

# Query
response = requests.post(
    "http://localhost:8000/query",
    json={
        "query": "What is the branching ratio?",
        "enable_react": True,
        "enable_refinement": True
    }
)
print(response.json()["response"])
```

### JavaScript/TypeScript
```javascript
const response = await fetch('http://localhost:8000/query', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    query: 'What is the branching ratio?',
    enable_react: true
  })
});
const data = await response.json();
console.log(data.response);
```

## Troubleshooting

1. **Port already in use**: Change the port with `RAG_API_PORT=8080`
2. **API key not found**: Make sure `GROQ_API_KEY` is exported
3. **Import errors**: Make sure you're in the correct directory and dependencies are installed
4. **Connection refused**: Make sure the server is running before testing


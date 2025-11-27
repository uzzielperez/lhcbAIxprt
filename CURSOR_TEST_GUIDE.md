# Testing RAG API in Cursor

## Quick Start

### 1. Make sure the API server is running

In a terminal:
```bash
cd /Users/uzzielperez/Desktop/phanalysis-rag
source venv/bin/activate
export GROQ_API_KEY="your_groq_api_key"
python rag_api.py
```

### 2. Test in Cursor

**Option A: Run the quick test**
```bash
# In Cursor's terminal or run the file
python test_quick.py
```

**Option B: Run the full test**
```bash
python test_in_cursor.py
```

**Option C: Test directly in Python**

Open a Python file in Cursor and run:

```python
from cursor_rag_client import query_rag

# Simple test
result = query_rag("Hello! Can you hear me?")
print(result["response"])
```

## Test Scripts

### `test_quick.py`
- Quick health check
- Simple query test
- Fast feedback

### `test_in_cursor.py`
- Full test suite
- Tests all endpoints
- Detailed output

## Using in Your Code

### Example 1: Simple Query

```python
from cursor_rag_client import query_rag

result = query_rag("What is the branching ratio?")
print(result["response"])
```

### Example 2: With ReAct Agent

```python
from cursor_rag_client import query_rag

result = query_rag(
    "What is the branching ratio measured by this paper?",
    enable_react=True,  # Use Sequential RAG Agent
    enable_refinement=True  # Use response refinement
)

print("Response:", result["response"])
print("Sources:", result["sources"])
print("Time:", result["execution_time"], "s")
```

### Example 3: Check Knowledge Graph

```python
from cursor_rag_client import get_knowledge_graph

kg = get_knowledge_graph()
print(f"Total nodes: {kg['total_nodes']}")
print(f"Categories: {kg['categories']}")
```

## Troubleshooting

**"Cannot connect to server"**
- Make sure `python rag_api.py` is running
- Check the server is on `http://localhost:8000`

**"Module not found"**
- Make sure you're in the venv: `source venv/bin/activate`
- Or install: `pip install requests`

**"API key error"**
- Export `GROQ_API_KEY` before starting the server

## Quick Test Commands

```bash
# Terminal 1: Start server
source venv/bin/activate
export GROQ_API_KEY="your_key"
python rag_api.py

# Terminal 2 (or Cursor): Test
python test_quick.py
```


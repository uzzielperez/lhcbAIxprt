# Install and Run RAG API

## Quick Install

```bash
cd /Users/uzzielperez/Desktop/phanalysis-rag

# Install dependencies
pip install fastapi uvicorn[standard] python-multipart pydantic

# Or use the install script
chmod +x install_api_deps.sh
./install_api_deps.sh
```

## Run the Server

```bash
# Set your API key
export GROQ_API_KEY="your_groq_api_key"

# Start the server
python rag_api.py
```

## Test It

In another terminal:

```bash
# Test the client
python example_cursor_usage.py

# Or simple test
python test_api_simple.py
```

## Use in Cursor

```python
from cursor_rag_client import query_rag

result = query_rag("What is the branching ratio?")
print(result["response"])
```


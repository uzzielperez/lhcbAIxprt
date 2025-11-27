# Quick Start Guide - RAG API

## Fix Dependencies First

The dependency conflicts are due to version mismatches. Run this to fix them:

```bash
cd /Users/uzzielperez/Desktop/phanalysis-rag

# Option 1: Use the fix script
chmod +x fix_dependencies.sh
./fix_dependencies.sh

# Option 2: Manual fix
pip install --upgrade "fastapi>=0.115.0" "starlette>=0.41.3" "anyio>=4.7.0"
```

## Start the Server

### 1. Set API Key
```bash
export GROQ_API_KEY="your_groq_api_key_here"
```

### 2. Start Server
```bash
# Option A: Using helper script
python run_api.py

# Option B: Direct
python rag_api.py
```

You should see:
```
============================================================
🚀 Starting RAG API Server
============================================================
📍 Server: http://127.0.0.1:8000
📚 API Docs: http://127.0.0.1:8000/docs
🔍 Health Check: http://127.0.0.1:8000/
============================================================
```

## Test the API

### In a new terminal:

**Option 1: Simple test**
```bash
python test_api_simple.py
```

**Option 2: Full test**
```bash
python test_api.py
```

**Option 3: Browser**
Open: http://localhost:8000/docs

**Option 4: curl**
```bash
# Health check
curl http://localhost:8000/

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the branching ratio?", "enable_react": false}'
```

## Common Issues

1. **Port 8000 busy**: Use `RAG_API_PORT=8080 python rag_api.py`
2. **Import errors**: Make sure you're in the correct directory
3. **API key error**: Export `GROQ_API_KEY` before starting
4. **Dependency conflicts**: Run `./fix_dependencies.sh` first

## Next Steps

Once the server is running:
- Visit http://localhost:8000/docs for interactive API documentation
- Use the API from Cursor or any HTTP client
- Check `README_API.md` for full API documentation


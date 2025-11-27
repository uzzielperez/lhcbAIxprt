# Troubleshooting RAG API

## Issue: ModuleNotFoundError: No module named 'fastapi'

### Solution 1: Check Python version
```bash
# Check which Python you're using
which python
which python3

# Make sure you're using the same Python for pip and python
python3 --version
pip3 --version
```

### Solution 2: Install with python3 explicitly
```bash
# Use python3 and pip3 explicitly
pip3 install fastapi uvicorn[standard] python-multipart pydantic

# Then run with python3
python3 rag_api.py
```

### Solution 3: Use the startup script
```bash
chmod +x start_rag_api.sh
./start_rag_api.sh
```

### Solution 4: Check your Python environment
```bash
# Run the check script
python3 check_setup.py
```

## Issue: Port 8000 already in use

```bash
# Use a different port
RAG_API_PORT=8080 python3 rag_api.py
```

## Issue: GROQ_API_KEY not found

```bash
# Set the API key before starting
export GROQ_API_KEY="your_key_here"
python3 rag_api.py
```

## Issue: Import errors from RAG modules

Make sure you're in the correct directory:
```bash
cd /Users/uzzielperez/Desktop/phanalysis-rag
python3 rag_api.py
```

## Quick Fix Commands

```bash
# 1. Check setup
python3 check_setup.py

# 2. Install missing dependencies
pip3 install fastapi uvicorn[standard] python-multipart pydantic requests

# 3. Set API key
export GROQ_API_KEY="your_key"

# 4. Start server
python3 rag_api.py
```


# Python Virtual Environment Setup

## Quick Start

### 1. Create Virtual Environment and Install Dependencies

```bash
cd /Users/uzzielperez/Desktop/phanalysis-rag
chmod +x setup_venv.sh
./setup_venv.sh
```

This will:
- Create a `venv` directory
- Install FastAPI and dependencies
- Install RAG dependencies

### 2. Activate and Run

**Option A: Use the helper script**
```bash
chmod +x activate_and_run.sh
export GROQ_API_KEY="your_groq_api_key"
./activate_and_run.sh
```

**Option B: Manual activation**
```bash
# Activate virtual environment
source venv/bin/activate

# Set API key
export GROQ_API_KEY="your_groq_api_key"

# Start server
python rag_api.py
```

### 3. Deactivate (when done)

```bash
deactivate
```

## What Gets Installed

- **FastAPI** - Web framework
- **Uvicorn** - ASGI server
- **Python-multipart** - File uploads
- **Pydantic** - Data validation
- **Requests** - HTTP client
- **All RAG dependencies** - From requirements.txt

## Benefits of Virtual Environment

✅ Isolated dependencies  
✅ No conflicts with system Python  
✅ Easy to recreate  
✅ Clean uninstall (just delete `venv/`)

## Troubleshooting

**If setup fails:**
```bash
# Make sure python3 is available
python3 --version

# Try manual setup
python3 -m venv venv
source venv/bin/activate
pip install fastapi uvicorn[standard] python-multipart pydantic requests
```

**If activation fails:**
```bash
# Make sure you're in the right directory
cd /Users/uzzielperez/Desktop/phanalysis-rag
source venv/bin/activate
```


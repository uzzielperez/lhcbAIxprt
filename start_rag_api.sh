#!/bin/bash
# Start RAG API server with proper Python environment

echo "🚀 Starting RAG API Server"
echo ""

# Check if GROQ_API_KEY is set
if [ -z "$GROQ_API_KEY" ]; then
    echo "⚠️  Warning: GROQ_API_KEY not set!"
    echo "   Set it with: export GROQ_API_KEY='your_key_here'"
    echo ""
fi

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1)
echo "Using: $PYTHON_VERSION"
echo ""

# Check if FastAPI is installed
python3 -c "import fastapi" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "📦 FastAPI not found. Installing dependencies..."
    pip3 install fastapi uvicorn[standard] python-multipart pydantic requests
    echo ""
fi

# Change to script directory
cd "$(dirname "$0")"

# Start the server
echo "🌐 Starting server on http://localhost:8000"
echo "📚 API docs: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop"
echo ""

python3 rag_api.py


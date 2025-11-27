#!/bin/bash
# Start the RAG API server

echo "🚀 Starting RAG API Server..."
echo ""

# Check if GROQ_API_KEY is set
if [ -z "$GROQ_API_KEY" ]; then
    echo "⚠️  Warning: GROQ_API_KEY not set in environment"
    echo "   Set it with: export GROQ_API_KEY='your_key_here'"
    echo ""
fi

# Check if FastAPI is installed
python3 -c "import fastapi" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "📦 Installing FastAPI dependencies..."
    pip install -r requirements_api.txt
    echo ""
fi

# Start the server
echo "🌐 Starting server on http://localhost:8000"
echo "📚 API docs will be available at http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

python3 rag_api.py


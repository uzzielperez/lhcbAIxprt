#!/bin/bash
# Activate virtual environment and run RAG API

cd "$(dirname "$0")"

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found!"
    echo "Run setup first: ./setup_venv.sh"
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

# Check if GROQ_API_KEY is set
if [ -z "$GROQ_API_KEY" ]; then
    echo "⚠️  Warning: GROQ_API_KEY not set!"
    echo "   Set it with: export GROQ_API_KEY='your_key_here'"
    echo ""
fi

# Start the server
echo "🚀 Starting RAG API Server"
echo "=========================="
echo ""
python rag_api.py


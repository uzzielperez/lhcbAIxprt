#!/bin/bash
# Fix dependency conflicts by installing compatible versions

echo "🔧 Fixing FastAPI dependencies..."
echo ""

# Install compatible FastAPI version that works with newer starlette
pip install --upgrade "fastapi>=0.115.0" "starlette>=0.41.3" "anyio>=4.7.0"

echo ""
echo "✅ Dependencies fixed!"
echo ""
echo "Now you can start the server with:"
echo "  python run_api.py"
echo "  or"
echo "  python rag_api.py"


#!/bin/bash
# Install API dependencies

echo "📦 Installing FastAPI dependencies..."
echo ""

pip install fastapi uvicorn[standard] python-multipart pydantic

echo ""
echo "✅ Installation complete!"
echo ""
echo "Now you can start the server with:"
echo "  python rag_api.py"


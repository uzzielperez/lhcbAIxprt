#!/bin/bash
# Fix Python environment issues

echo "🔍 Diagnosing Python Environment"
echo "=================================="
echo ""

# Check Python versions
echo "Python versions:"
python --version 2>&1 || echo "  python: not found"
python3 --version 2>&1 || echo "  python3: not found"
echo ""

# Check pip versions
echo "Pip versions:"
pip --version 2>&1 || echo "  pip: not found"
pip3 --version 2>&1 || echo "  pip3: not found"
echo ""

# Check which Python is being used
echo "Which Python:"
which python
which python3
echo ""

# Check if FastAPI is installed for python3
echo "Checking FastAPI installation:"
python3 -c "import fastapi; print(f'✅ FastAPI {fastapi.__version__} found')" 2>&1 || echo "❌ FastAPI not found for python3"
echo ""

# Install FastAPI for python3
echo "Installing FastAPI for python3..."
python3 -m pip install --user fastapi uvicorn[standard] python-multipart pydantic requests

echo ""
echo "✅ Installation complete!"
echo ""
echo "Now try: python3 rag_api.py"


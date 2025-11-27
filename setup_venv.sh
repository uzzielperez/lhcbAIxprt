#!/bin/bash
# Setup Python virtual environment for RAG API

echo "🐍 Setting up Python Virtual Environment"
echo "=========================================="
echo ""

# Change to script directory
cd "$(dirname "$0")"

# Check if venv already exists
if [ -d "venv" ]; then
    echo "⚠️  Virtual environment already exists"
    read -p "Remove and recreate? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "🗑️  Removing old virtual environment..."
        rm -rf venv
    else
        echo "Using existing virtual environment"
        echo ""
        echo "To activate: source venv/bin/activate"
        echo "To start server: python rag_api.py"
        exit 0
    fi
fi

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "✅ Virtual environment created"
echo ""
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install all dependencies from requirements file
if [ -f "requirements_api_full.txt" ]; then
    echo ""
    echo "📥 Installing all dependencies from requirements_api_full.txt..."
    pip install -r requirements_api_full.txt
else
    # Fallback: Install individually
    echo ""
    echo "📥 Installing API dependencies..."
    pip install fastapi uvicorn[standard] python-multipart pydantic requests
    
    echo ""
    echo "📥 Installing Streamlit..."
    pip install streamlit
    
    echo ""
    echo "📥 Installing RAG dependencies..."
    pip install groq pandas numpy pillow beautifulsoup4 PyPDF2
fi

# Install RAG dependencies (if requirements.txt exists)
if [ -f "requirements.txt" ]; then
    echo ""
    echo "📥 Installing additional RAG dependencies..."
    pip install -r requirements.txt
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "=========================================="
echo "🚀 To use the RAG API:"
echo "=========================================="
echo ""
echo "1. Activate the virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. Set your API key:"
echo "   export GROQ_API_KEY='your_key_here'"
echo ""
echo "3. Start the server:"
echo "   python rag_api.py"
echo ""
echo "4. To deactivate when done:"
echo "   deactivate"
echo ""


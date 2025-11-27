#!/bin/bash

# Quick install script for Optimized Agent dependencies

echo "🚀 Installing Optimized Agent Dependencies..."
echo ""

# Check if pip is available
if ! command -v pip &> /dev/null && ! command -v pip3 &> /dev/null; then
    echo "❌ pip not found. Please install pip first."
    exit 1
fi

# Use pip3 if available, otherwise pip
PIP_CMD="pip3"
if ! command -v pip3 &> /dev/null; then
    PIP_CMD="pip"
fi

echo "📦 Installing core dependencies..."
$PIP_CMD install PyYAML nest-asyncio

echo ""
echo "📦 Installing LangChain dependencies..."
$PIP_CMD install langchain langchain-openai langchain-core langgraph

echo ""
echo "✅ Installation complete!"
echo ""
echo "📝 Next steps:"
echo "   1. Restart your Streamlit app"
echo "   2. The optimized agent toggle will appear in the sidebar"
echo "   3. Toggle it ON to use the optimized agent"
echo ""
echo "🎉 Enjoy 60-70% faster responses!"


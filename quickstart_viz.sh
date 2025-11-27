#!/bin/bash
# Quick Start Visualization Script for ACE Knowledge Graph

echo "🧠 ACE Knowledge Graph Quick Start"
echo "==================================="
echo ""

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3."
    exit 1
fi

# Check for knowledge graph files
KG_FILE=""
if [ -f "ace_knowledge_graph.pkl" ]; then
    KG_FILE="ace_knowledge_graph.pkl"
elif [ -f "shifter_docs_ace_ace.pkl" ]; then
    KG_FILE="shifter_docs_ace_ace.pkl"
elif [ -f "shifter_docs_vision_ace.pkl" ]; then
    KG_FILE="shifter_docs_vision_ace.pkl"
fi

if [ -z "$KG_FILE" ]; then
    echo "❌ No knowledge graph files found!"
    echo ""
    echo "💡 You need to build the knowledge graph first:"
    echo "   1. Run: streamlit run shifter_rag_app_ace.py"
    echo "   2. Upload some documents"
    echo "   3. Ask questions and provide feedback"
    echo "   4. Come back and run this script again"
    echo ""
    exit 1
fi

echo "✅ Found knowledge graph: $KG_FILE"
echo ""

# Check for dependencies
echo "🔍 Checking dependencies..."
python3 -c "import networkx" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  NetworkX not installed"
    echo "   Installing visualization dependencies..."
    pip3 install networkx matplotlib pandas
fi

# Run visualization
echo ""
echo "🎨 Running visualization..."
echo ""
python3 visualize_knowledge_graph.py

# Open web visualization if JSON was created
if [ -f "knowledge_graph.json" ]; then
    echo ""
    echo "✅ JSON export created!"
    echo "🌐 Opening web visualization..."
    
    if [[ "$OSTYPE" == "darwin"* ]]; then
        open visualize_kg_web.html
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        xdg-open visualize_kg_web.html
    fi
fi

echo ""
echo "✅ Done!"


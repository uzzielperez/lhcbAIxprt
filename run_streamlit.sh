#!/bin/bash
# Run Streamlit RAG app

cd /Users/uzzielperez/Desktop/phanalysis-rag

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "Streamlit not found. Installing..."
    pip install streamlit
fi

# Run the simple RAG app (you can change this to another app)
echo "Starting Streamlit app: shifter_rag_app_simple.py"
echo "The app will be available at http://localhost:8501"
echo ""
streamlit run shifter_rag_app_simple.py


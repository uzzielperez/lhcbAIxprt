#!/usr/bin/env python3
"""Direct RAG query - Run this to get your answer"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

try:
    from cursor_rag_client import query_rag
    
    question = "What is the branching ratio measured by this paper?"
    
    print("🔍 Querying RAG System...")
    print("=" * 70)
    print(f"Question: {question}")
    print("=" * 70)
    print()
    
    # Query with ReAct enabled for comprehensive search
    result = query_rag(
        question,
        enable_react=True,  # Use Sequential RAG Agent
        enable_refinement=False
    )
    
    print("✅ RESPONSE FROM RAG SYSTEM:")
    print("=" * 70)
    print(result['response'])
    print("=" * 70)
    print()
    print(f"📚 Sources: {', '.join(result['sources']) if result['sources'] else 'None'}")
    print(f"⏱️  Execution time: {result['execution_time']:.2f} seconds")
    print(f"🧠 Knowledge Graph: {result['ace_metrics'].get('knowledge_graph_size', 0)} nodes")
    
except ConnectionError as e:
    print("❌ Cannot connect to RAG API server!")
    print()
    print("💡 The server needs to be running first.")
    print()
    print("To start the server, run in a terminal:")
    print("  cd /Users/uzzielperez/Desktop/phanalysis-rag")
    print("  source venv/bin/activate")
    print("  export GROQ_API_KEY='your_groq_api_key'")
    print("  python rag_api.py")
    print()
    print("Then run this script again in another terminal or in Cursor.")
    sys.exit(1)
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)


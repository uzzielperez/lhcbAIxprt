#!/usr/bin/env python3
"""Answer a question using the RAG system"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

try:
    from cursor_rag_client import query_rag
    
    question = "What is the branching ratio measured by this paper?"
    
    print("🔍 Querying your RAG system...")
    print(f"Question: {question}\n")
    
    # Query with ReAct enabled for comprehensive search
    result = query_rag(
        question,
        enable_react=True,  # Use Sequential RAG Agent for iterative search
        enable_refinement=False
    )
    
    print("=" * 70)
    print("RAG SYSTEM RESPONSE:")
    print("=" * 70)
    print(result['response'])
    print("=" * 70)
    print(f"\n📚 Sources: {', '.join(result['sources']) if result['sources'] else 'None'}")
    print(f"⏱️  Execution time: {result['execution_time']:.2f} seconds")
    print(f"🧠 Knowledge Graph: {result['ace_metrics'].get('knowledge_graph_size', 0)} nodes")
    
except ConnectionError as e:
    print(f"❌ {e}")
    print("\n💡 To start the server:")
    print("   1. source venv/bin/activate")
    print("   2. export GROQ_API_KEY='your_key'")
    print("   3. python rag_api.py")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Make sure cursor_rag_client.py is in the same directory")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()


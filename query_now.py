#!/usr/bin/env python3
"""Query RAG system now"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

try:
    import requests
    from cursor_rag_client import query_rag
    
    question = "What is the branching ratio measured by this paper?"
    
    print("🔍 Querying your RAG system...")
    print(f"Question: {question}\n")
    print("=" * 70)
    
    # Query with ReAct enabled
    result = query_rag(
        question,
        enable_react=True,
        enable_refinement=False
    )
    
    print("\n✅ RAG SYSTEM RESPONSE:")
    print("=" * 70)
    print(result['response'])
    print("=" * 70)
    print(f"\n📚 Sources: {', '.join(result['sources']) if result['sources'] else 'None'}")
    print(f"⏱️  Execution time: {result['execution_time']:.2f} seconds")
    print(f"🧠 Knowledge Graph nodes: {result['ace_metrics'].get('knowledge_graph_size', 0)}")
    
except ConnectionError as e:
    print(f"❌ Cannot connect to RAG API server!")
    print(f"\n{e}")
    print("\n💡 To start the server, run in a terminal:")
    print("   cd /Users/uzzielperez/Desktop/phanalysis-rag")
    print("   source venv/bin/activate")
    print("   export GROQ_API_KEY='your_groq_api_key'")
    print("   python rag_api.py")
    print("\n   Then run this script again.")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("   Make sure requests is installed: pip install requests")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()


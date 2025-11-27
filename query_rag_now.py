#!/usr/bin/env python3
"""
Query RAG system - Run this to test your question
"""

from cursor_rag_client import query_rag
import sys

# Get question from command line or use default
question = sys.argv[1] if len(sys.argv) > 1 else "What is the branching ratio measured by this paper?"

print("🔍 Querying RAG System...")
print("=" * 60)
print(f"Question: {question}")
print("=" * 60)
print()

try:
    # Query with ReAct enabled for comprehensive search
    result = query_rag(
        question,
        enable_react=True,  # Use Sequential RAG Agent
        enable_refinement=False
    )
    
    print("✅ Response from RAG System:")
    print("-" * 60)
    print(result['response'])
    print("-" * 60)
    print()
    print(f"📚 Sources: {result['sources']}")
    print(f"⏱️  Execution time: {result['execution_time']:.2f}s")
    print(f"🧠 Knowledge Graph nodes: {result['ace_metrics'].get('knowledge_graph_size', 0)}")
    
except ConnectionError as e:
    print(f"❌ {e}")
    print("\n💡 Make sure the API server is running:")
    print("   source venv/bin/activate")
    print("   export GROQ_API_KEY='your_key'")
    print("   python rag_api.py")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()


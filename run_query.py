#!/usr/bin/env python3
"""Run a RAG query - used by Cursor to query the RAG system"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from cursor_rag_client import query_rag

if __name__ == "__main__":
    question = "What is the branching ratio measured by this paper?"
    
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    
    print(f"🔍 Querying RAG: {question}\n")
    
    try:
        result = query_rag(
            question,
            enable_react=True,
            enable_refinement=False
        )
        
        print("=" * 70)
        print("RAG RESPONSE:")
        print("=" * 70)
        print(result['response'])
        print("=" * 70)
        print(f"\n📚 Sources: {result['sources']}")
        print(f"⏱️  Time: {result['execution_time']:.2f}s")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n💡 Make sure the API server is running:")
        print("   python rag_api.py")


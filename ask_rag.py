#!/usr/bin/env python3
"""
Simple RAG query interface - Easy to use from Cursor chat

Usage:
    python ask_rag.py "What is the branching ratio?"
    
Or import and use:
    from ask_rag import ask
    ask("What is the branching ratio?")
"""

import sys
import os

# Add RAG directory to path
RAG_DIR = "/Users/uzzielperez/Desktop/phanalysis-rag"
sys.path.insert(0, RAG_DIR)

def ask(question: str, use_react: bool = True, use_refinement: bool = False):
    """
    Ask the RAG system a question.
    
    Args:
        question: Your question
        use_react: Use Sequential RAG Agent (default: True)
        use_refinement: Use response refinement (default: False)
    
    Returns:
        Dictionary with response, sources, etc.
    """
    try:
        from cursor_rag_client import query_rag
        
        print(f"🔍 Querying RAG: {question}")
        print("=" * 70)
        
        result = query_rag(
            question,
            enable_react=use_react,
            enable_refinement=use_refinement
        )
        
        print("\n✅ Response:")
        print("=" * 70)
        print(result['response'])
        print("=" * 70)
        print(f"\n📚 Sources: {', '.join(result['sources']) if result['sources'] else 'None'}")
        print(f"⏱️  Time: {result['execution_time']:.2f}s")
        
        return result
        
    except ConnectionError as e:
        print(f"❌ {e}")
        print("\n💡 Start the server:")
        print(f"   cd {RAG_DIR}")
        print("   source venv/bin/activate")
        print("   export GROQ_API_KEY='your_key'")
        print("   python rag_api.py")
        return None
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        ask(question)
    else:
        # Default question
        ask("What is the branching ratio measured by this paper?")


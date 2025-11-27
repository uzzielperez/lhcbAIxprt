#!/usr/bin/env python3
"""
RAG Chat Interface - Simple interface for Cursor to query RAG system

Cursor can execute this file directly to query the RAG system.
"""

import sys
import os
import json

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

def query_rag_simple(question: str, use_react: bool = True) -> str:
    """
    Simple function to query RAG - Cursor can call this directly.
    
    Args:
        question: The question to ask
        use_react: Whether to use ReAct agent
    
    Returns:
        The RAG response as a string
    """
    try:
        from cursor_rag_client import query_rag
        
        result = query_rag(
            question,
            enable_react=use_react,
            enable_refinement=False
        )
        
        response = result['response']
        sources = result.get('sources', [])
        
        # Format response with sources
        formatted = f"{response}\n\n📚 Sources: {', '.join(sources) if sources else 'None'}"
        return formatted
        
    except ConnectionError:
        return "❌ Error: RAG API server is not running. Start it with: python rag_api.py"
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Main execution - Cursor can run this file directly
if __name__ == "__main__":
    # Get question from command line arguments
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        # Default question
        question = "What is the branching ratio measured by this paper?"
    
    # Query and print result
    result = query_rag_simple(question, use_react=True)
    print(result)


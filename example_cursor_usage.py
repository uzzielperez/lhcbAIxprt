#!/usr/bin/env python3
"""
Example: Using RAG system from Cursor

This demonstrates how to use the RAG API from Cursor IDE.
"""

from cursor_rag_client import (
    query_rag,
    query_rag_vision,
    upload_document,
    get_knowledge_graph,
    list_documents
)


def example_simple_query():
    """Example: Simple text query"""
    print("=" * 60)
    print("Example 1: Simple Query")
    print("=" * 60)
    
    result = query_rag("What is the branching ratio?")
    
    print(f"\nResponse:\n{result['response']}\n")
    print(f"Sources: {result['sources']}")
    print(f"Execution time: {result['execution_time']:.2f}s")


def example_react_query():
    """Example: Query with ReAct agent"""
    print("\n" + "=" * 60)
    print("Example 2: Query with ReAct Agent")
    print("=" * 60)
    
    result = query_rag(
        "What is the branching ratio measured by this paper?",
        enable_react=True,  # Enable Sequential RAG Agent
        enable_refinement=False
    )
    
    print(f"\nResponse:\n{result['response'][:500]}...\n")
    print(f"Sources: {result['sources']}")
    print(f"ACE Metrics: {result['ace_metrics']}")


def example_refined_query():
    """Example: Query with refinement"""
    print("\n" + "=" * 60)
    print("Example 3: Query with Refinement")
    print("=" * 60)
    
    result = query_rag(
        "Explain the analysis methodology",
        enable_react=False,
        enable_refinement=True  # Enable response refinement
    )
    
    print(f"\nResponse:\n{result['response'][:500]}...\n")
    print(f"Execution time: {result['execution_time']:.2f}s")


def example_upload_document():
    """Example: Upload a document"""
    print("\n" + "=" * 60)
    print("Example 4: Upload Document")
    print("=" * 60)
    
    # Replace with actual file path
    file_path = "example_document.pdf"
    
    try:
        result = upload_document(file_path)
        print(f"\n✅ Uploaded: {result['filename']}")
        print(f"Total documents: {result['document_count']}")
    except FileNotFoundError:
        print(f"\n⚠️  File not found: {file_path}")
        print("   (This is just an example - replace with actual file)")


def example_knowledge_graph():
    """Example: Get knowledge graph info"""
    print("\n" + "=" * 60)
    print("Example 5: Knowledge Graph Info")
    print("=" * 60)
    
    kg = get_knowledge_graph()
    
    print(f"\nTotal nodes: {kg['total_nodes']}")
    print(f"Categories: {kg['categories']}")
    print(f"\nTop nodes:")
    for node in kg['top_nodes'][:3]:
        print(f"  - {node['category']}: {node['content'][:100]}...")


def example_list_documents():
    """Example: List all documents"""
    print("\n" + "=" * 60)
    print("Example 6: List Documents")
    print("=" * 60)
    
    docs = list_documents()
    
    print(f"\nTotal documents: {docs['total_documents']}")
    for doc in docs['documents']:
        print(f"  - {doc['filename']} ({doc['file_type']})")


if __name__ == "__main__":
    print("🚀 RAG System Examples for Cursor")
    print("\nMake sure the RAG API server is running:")
    print("  python rag_api.py\n")
    
    try:
        # Run examples
        example_simple_query()
        # example_react_query()  # Uncomment to test ReAct
        # example_refined_query()  # Uncomment to test refinement
        # example_upload_document()  # Uncomment to test upload
        example_knowledge_graph()
        example_list_documents()
        
        print("\n" + "=" * 60)
        print("✅ Examples completed!")
        print("=" * 60)
        
    except ConnectionError as e:
        print(f"\n❌ Connection Error: {e}")
        print("\n💡 Start the server first:")
        print("   python rag_api.py")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


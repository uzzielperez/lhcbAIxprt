#!/usr/bin/env python3
"""
Simple test script for the RAG API.
"""

import requests
import json

API_URL = "http://localhost:8000"

def test_health():
    """Test health check endpoint."""
    print("🔍 Testing health check...")
    response = requests.get(f"{API_URL}/")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_query():
    """Test text query endpoint."""
    print("🔍 Testing text query...")
    response = requests.post(
        f"{API_URL}/query",
        json={
            "query": "What is the branching ratio?",
            "model": "llama-3.1-8b-instant",
            "use_memory": True,
            "enable_react": False,
            "enable_refinement": False
        }
    )
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Response: {result['response'][:200]}...")
        print(f"Sources: {result['sources']}")
        print(f"Execution time: {result['execution_time']:.2f}s")
    else:
        print(f"Error: {response.text}")
    print()

def test_documents():
    """Test document listing."""
    print("🔍 Testing document list...")
    response = requests.get(f"{API_URL}/documents")
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Total documents: {result['total_documents']}")
        for doc in result['documents'][:5]:
            print(f"  - {doc['filename']}")
    print()

def test_knowledge_graph():
    """Test knowledge graph endpoint."""
    print("🔍 Testing knowledge graph...")
    response = requests.get(f"{API_URL}/knowledge-graph")
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Total nodes: {result['total_nodes']}")
        print(f"Categories: {result['categories']}")
    print()

if __name__ == "__main__":
    print("🚀 Testing RAG API\n")
    print("=" * 50)
    
    try:
        test_health()
        test_documents()
        test_knowledge_graph()
        test_query()
        
        print("=" * 50)
        print("✅ All tests completed!")
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to API. Make sure the server is running:")
        print("   python rag_api.py")
    except Exception as e:
        print(f"❌ Error: {e}")


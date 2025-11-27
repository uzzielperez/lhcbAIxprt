#!/usr/bin/env python3
"""
Test RAG API from Cursor IDE

Run this script in Cursor to test the RAG API connection.
Make sure the API server is running first: python rag_api.py
"""

import requests
import json
from cursor_rag_client import query_rag, get_knowledge_graph, list_documents

# API URL
API_URL = "http://localhost:8000"

def test_connection():
    """Test if the API server is running"""
    print("🔍 Testing API Connection...")
    print("=" * 60)
    
    try:
        response = requests.get(f"{API_URL}/", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("✅ API Server is running!")
            print(f"   Status: {data.get('status', 'unknown')}")
            print(f"   RAG Initialized: {data.get('rag_initialized', False)}")
            print(f"   Documents Loaded: {data.get('documents_loaded', 0)}")
            print(f"   Knowledge Graph Nodes: {data.get('knowledge_graph_nodes', 0)}")
            return True
        else:
            print(f"❌ Server returned error: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API server!")
        print("\n💡 Make sure the server is running:")
        print("   1. Activate venv: source venv/bin/activate")
        print("   2. Set API key: export GROQ_API_KEY='your_key'")
        print("   3. Start server: python rag_api.py")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_simple_query():
    """Test a simple query"""
    print("\n" + "=" * 60)
    print("📝 Testing Simple Query...")
    print("=" * 60)
    
    try:
        result = query_rag(
            "Hello! Can you hear me?",
            enable_react=False,
            enable_refinement=False
        )
        
        print("✅ Query successful!")
        print(f"\nResponse:\n{result['response']}\n")
        print(f"Sources: {result['sources']}")
        print(f"Execution time: {result['execution_time']:.2f}s")
        return True
    except Exception as e:
        print(f"❌ Query failed: {e}")
        return False

def test_react_query():
    """Test query with ReAct agent"""
    print("\n" + "=" * 60)
    print("🔄 Testing ReAct Query...")
    print("=" * 60)
    
    try:
        result = query_rag(
            "What is the branching ratio?",
            enable_react=True,  # Enable Sequential RAG Agent
            enable_refinement=False
        )
        
        print("✅ ReAct query successful!")
        print(f"\nResponse preview:\n{result['response'][:300]}...\n")
        print(f"Sources: {result['sources']}")
        print(f"Execution time: {result['execution_time']:.2f}s")
        print(f"ACE Metrics: {result['ace_metrics']}")
        return True
    except Exception as e:
        print(f"❌ ReAct query failed: {e}")
        return False

def test_knowledge_graph():
    """Test knowledge graph access"""
    print("\n" + "=" * 60)
    print("🧠 Testing Knowledge Graph...")
    print("=" * 60)
    
    try:
        kg = get_knowledge_graph()
        print("✅ Knowledge graph retrieved!")
        print(f"   Total nodes: {kg['total_nodes']}")
        print(f"   Categories: {kg['categories']}")
        return True
    except Exception as e:
        print(f"❌ Knowledge graph failed: {e}")
        return False

def test_documents():
    """Test document listing"""
    print("\n" + "=" * 60)
    print("📄 Testing Document List...")
    print("=" * 60)
    
    try:
        docs = list_documents()
        print("✅ Documents retrieved!")
        print(f"   Total documents: {docs['total_documents']}")
        for doc in docs['documents'][:5]:
            print(f"   - {doc['filename']} ({doc['file_type']})")
        return True
    except Exception as e:
        print(f"❌ Document list failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Testing RAG API from Cursor")
    print("=" * 60)
    print(f"API URL: {API_URL}")
    print("=" * 60)
    print()
    
    # Test connection first
    if not test_connection():
        print("\n❌ Cannot connect to API. Please start the server first.")
        return
    
    # Run tests
    results = []
    
    results.append(("Simple Query", test_simple_query()))
    results.append(("Knowledge Graph", test_knowledge_graph()))
    results.append(("Documents", test_documents()))
    
    # Only test ReAct if user has documents
    try:
        docs = list_documents()
        if docs['total_documents'] > 0:
            results.append(("ReAct Query", test_react_query()))
    except:
        pass
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 Test Summary")
    print("=" * 60)
    
    for test_name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    passed_count = sum(1 for _, p in results if p)
    total_count = len(results)
    
    print(f"\nResults: {passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        print("\n🎉 All tests passed! RAG API is working correctly.")
        print("\n💡 You can now use the RAG system from Cursor:")
        print("   from cursor_rag_client import query_rag")
        print("   result = query_rag('Your question here')")
    else:
        print("\n⚠️  Some tests failed. Check the errors above.")

if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Simple API test - just test the health endpoint.
"""

import requests
import json

API_URL = "http://localhost:8000"

def main():
    print("🧪 Testing RAG API")
    print("=" * 50)
    print()
    
    try:
        # Test health check
        print("1️⃣  Testing health check...")
        response = requests.get(f"{API_URL}/", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            print("   ✅ Server is running!")
            print(f"   Status: {data.get('status', 'unknown')}")
            print(f"   RAG Initialized: {data.get('rag_initialized', False)}")
            print(f"   ACE Initialized: {data.get('ace_initialized', False)}")
            print(f"   Documents: {data.get('documents_loaded', 0)}")
            print(f"   Knowledge Graph Nodes: {data.get('knowledge_graph_nodes', 0)}")
            print()
            
            # Test query if server is ready
            if data.get('rag_initialized'):
                print("2️⃣  Testing query endpoint...")
                query_response = requests.post(
                    f"{API_URL}/query",
                    json={
                        "query": "Hello, can you hear me?",
                        "model": "llama-3.1-8b-instant",
                        "use_memory": False,
                        "enable_react": False,
                        "enable_refinement": False
                    },
                    timeout=30
                )
                
                if query_response.status_code == 200:
                    result = query_response.json()
                    print("   ✅ Query successful!")
                    print(f"   Response: {result['response'][:150]}...")
                    print(f"   Execution time: {result['execution_time']:.2f}s")
                else:
                    print(f"   ⚠️  Query failed: {query_response.status_code}")
                    print(f"   Error: {query_response.text[:200]}")
        else:
            print(f"   ❌ Health check failed: HTTP {response.status_code}")
            print(f"   Response: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("   ❌ Could not connect to API server!")
        print("   Make sure the server is running:")
        print("   python run_api.py")
        print("   or")
        print("   python rag_api.py")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print()
    print("=" * 50)
    print("💡 Visit http://localhost:8000/docs for interactive API docs")

if __name__ == "__main__":
    main()


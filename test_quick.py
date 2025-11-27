#!/usr/bin/env python3
"""
Quick test - Just check if API is running and do a simple query
"""

import requests

API_URL = "http://localhost:8000"

print("🧪 Quick RAG API Test")
print("=" * 40)

# Test 1: Health check
try:
    response = requests.get(f"{API_URL}/", timeout=5)
    if response.status_code == 200:
        data = response.json()
        print("✅ Server is running!")
        print(f"   Documents: {data.get('documents_loaded', 0)}")
        print(f"   KG Nodes: {data.get('knowledge_graph_nodes', 0)}")
    else:
        print(f"❌ Server error: {response.status_code}")
        exit(1)
except requests.exceptions.ConnectionError:
    print("❌ Cannot connect to server!")
    print("\n💡 Start the server:")
    print("   source venv/bin/activate")
    print("   export GROQ_API_KEY='your_key'")
    print("   python rag_api.py")
    exit(1)

# Test 2: Simple query
print("\n📝 Testing query...")
try:
    response = requests.post(
        f"{API_URL}/query",
        json={
            "query": "Hello! Can you hear me?",
            "enable_react": False,
            "enable_refinement": False
        },
        timeout=30
    )
    
    if response.status_code == 200:
        result = response.json()
        print("✅ Query successful!")
        print(f"\nResponse: {result['response'][:200]}...")
        print(f"Time: {result['execution_time']:.2f}s")
    else:
        print(f"❌ Query failed: {response.status_code}")
        print(f"Error: {response.text[:200]}")
except Exception as e:
    print(f"❌ Error: {e}")

print("\n✅ Test complete!")


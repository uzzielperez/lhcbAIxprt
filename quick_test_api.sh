#!/bin/bash
# Quick test script for the RAG API

API_URL="http://localhost:8000"

echo "🧪 Testing RAG API"
echo "=================="
echo ""

# Test 1: Health check
echo "1️⃣  Testing health check..."
response=$(curl -s -w "\n%{http_code}" "$API_URL/")
http_code=$(echo "$response" | tail -n1)
body=$(echo "$response" | head -n-1)

if [ "$http_code" = "200" ]; then
    echo "   ✅ Health check passed"
    echo "   Response: $body" | python3 -m json.tool 2>/dev/null || echo "   $body"
else
    echo "   ❌ Health check failed (HTTP $http_code)"
    echo "   Make sure the server is running: python3 rag_api.py"
    exit 1
fi
echo ""

# Test 2: List documents
echo "2️⃣  Testing document list..."
response=$(curl -s -w "\n%{http_code}" "$API_URL/documents")
http_code=$(echo "$response" | tail -n1)
body=$(echo "$response" | head -n-1)

if [ "$http_code" = "200" ]; then
    echo "   ✅ Document list retrieved"
    echo "   Response: $body" | python3 -m json.tool 2>/dev/null || echo "   $body"
else
    echo "   ⚠️  Document list failed (HTTP $http_code)"
fi
echo ""

# Test 3: Knowledge graph
echo "3️⃣  Testing knowledge graph..."
response=$(curl -s -w "\n%{http_code}" "$API_URL/knowledge-graph")
http_code=$(echo "$response" | tail -n1)
body=$(echo "$response" | head -n-1)

if [ "$http_code" = "200" ]; then
    echo "   ✅ Knowledge graph retrieved"
    echo "   Response: $body" | python3 -m json.tool 2>/dev/null || echo "   $body"
else
    echo "   ⚠️  Knowledge graph failed (HTTP $http_code)"
fi
echo ""

# Test 4: Query (if documents exist)
echo "4️⃣  Testing query endpoint..."
query_json='{"query": "What is the branching ratio?", "model": "llama-3.1-8b-instant", "use_memory": true, "enable_react": false, "enable_refinement": false}'
response=$(curl -s -w "\n%{http_code}" -X POST "$API_URL/query" \
    -H "Content-Type: application/json" \
    -d "$query_json")
http_code=$(echo "$response" | tail -n1)
body=$(echo "$response" | head -n-1)

if [ "$http_code" = "200" ]; then
    echo "   ✅ Query successful"
    echo "   Response preview:" 
    echo "$body" | python3 -c "import sys, json; data=json.load(sys.stdin); print('   ', data['response'][:200] + '...' if len(data['response']) > 200 else data['response'])" 2>/dev/null || echo "   $body"
else
    echo "   ⚠️  Query failed (HTTP $http_code)"
    echo "   Error: $body"
fi
echo ""

echo "✅ Testing complete!"
echo ""
echo "💡 Tip: Visit http://localhost:8000/docs for interactive API documentation"


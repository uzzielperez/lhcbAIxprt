#!/usr/bin/env python3
"""
Simple script to run the RAG API server with proper error handling.
"""

import os
import sys

# Check for GROQ_API_KEY
if not os.getenv("GROQ_API_KEY"):
    print("⚠️  Warning: GROQ_API_KEY not set!")
    print("   Set it with: export GROQ_API_KEY='your_key_here'")
    print("   Or the API will fail when processing queries.")
    print()

# Change to script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# Import and run
try:
    from rag_api import app
    import uvicorn
    
    port = int(os.getenv("RAG_API_PORT", "8000"))
    host = os.getenv("RAG_API_HOST", "127.0.0.1")
    
    print("=" * 60)
    print("🚀 Starting RAG API Server")
    print("=" * 60)
    print(f"📍 Server: http://{host}:{port}")
    print(f"📚 API Docs: http://{host}:{port}/docs")
    print(f"🔍 Health Check: http://{host}:{port}/")
    print("=" * 60)
    print()
    
    uvicorn.run(app, host=host, port=port, log_level="info")
    
except KeyboardInterrupt:
    print("\n\n👋 Server stopped by user")
    sys.exit(0)
except Exception as e:
    print(f"\n❌ Error starting server: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)


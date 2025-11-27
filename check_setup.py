#!/usr/bin/env python3
"""
Check if all dependencies are installed correctly.
"""

import sys

print("🔍 Checking RAG API Setup")
print("=" * 50)
print(f"Python version: {sys.version}")
print(f"Python executable: {sys.executable}")
print()

# Check required modules
modules = [
    "fastapi",
    "uvicorn",
    "pydantic",
    "requests",
    "groq",
    "streamlit"
]

missing = []
for module in modules:
    try:
        __import__(module)
        print(f"✅ {module}")
    except ImportError:
        print(f"❌ {module} - MISSING")
        missing.append(module)

print()
if missing:
    print("⚠️  Missing modules. Install with:")
    print(f"   pip install {' '.join(missing)}")
else:
    print("✅ All required modules are installed!")
    print()
    print("You can now start the server with:")
    print("   python rag_api.py")


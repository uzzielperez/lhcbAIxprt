#!/usr/bin/env python3
"""Check for syntax errors in shifter_rag_app_vision.py"""
import ast
import sys

def check_syntax(filename):
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            source = f.read()
        
        # Try to parse the AST
        ast.parse(source)
        print(f"✅ {filename}: No syntax errors found!")
        return True
    except SyntaxError as e:
        print(f"❌ {filename}: Syntax error found!")
        print(f"   Line {e.lineno}: {e.text}")
        print(f"   Error: {e.msg}")
        if e.offset:
            print(f"   Position: {e.offset}")
        return False
    except Exception as e:
        print(f"⚠️ {filename}: Error checking syntax: {e}")
        return False

if __name__ == "__main__":
    filename = "shifter_rag_app_vision.py"
    success = check_syntax(filename)
    sys.exit(0 if success else 1)


#!/usr/bin/env python3
"""
Script to manually delete the knowledge graph.

This script clears:
- The in-memory knowledge graph
- The pickle file (ace_knowledge_graph.pkl)
- Related ACE state files
"""

import os
import glob
import pickle
from pathlib import Path

def clear_knowledge_graph():
    """Clear the knowledge graph files."""
    
    print("🗑️  Clearing knowledge graph...")
    
    # List of files to delete
    files_to_delete = [
        "ace_knowledge_graph.pkl",
        "test_ace_state_ace_system.pkl",
    ]
    
    # Also check for any ACE-related pickle files
    ace_files = glob.glob("*ace*.pkl")
    files_to_delete.extend(ace_files)
    
    deleted_count = 0
    for file_path in set(files_to_delete):  # Use set to avoid duplicates
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                print(f"   ✅ Deleted: {file_path}")
                deleted_count += 1
            except Exception as e:
                print(f"   ❌ Error deleting {file_path}: {e}")
        else:
            print(f"   ⚪ Not found: {file_path}")
    
    print(f"\n✅ Cleared {deleted_count} knowledge graph file(s)")
    print("\n💡 Note: The knowledge graph will be recreated when you use the RAG system again.")
    print("   To also clear it from memory in a running Streamlit app, use the 'Reset System' button.")

if __name__ == "__main__":
    clear_knowledge_graph()


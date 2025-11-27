#!/usr/bin/env python3
"""
Script to clear all old documents and FAQs from the RAG system
"""

import os
import glob
import pickle

def clear_all_documents():
    """Clear all document pickle files and reset the system"""
    
    # Find all pickle files related to documents
    pickle_files = glob.glob("shifter_docs*.pkl")
    pickle_files.extend(glob.glob("*_docs*.pkl"))
    
    print("🗑️  Clearing old documents...")
    print(f"Found {len(pickle_files)} pickle files to delete:")
    
    deleted_count = 0
    for pkl_file in pickle_files:
        try:
            os.remove(pkl_file)
            print(f"  ✅ Deleted: {pkl_file}")
            deleted_count += 1
        except Exception as e:
            print(f"  ❌ Error deleting {pkl_file}: {e}")
    
    print(f"\n✅ Successfully deleted {deleted_count} files")
    print("\n📝 Next steps:")
    print("  1. Run: streamlit run shifter_rag_app_ace_vision.py")
    print("  2. Upload your new documents in the sidebar")
    print("  3. Start asking questions!")

if __name__ == "__main__":
    clear_all_documents()


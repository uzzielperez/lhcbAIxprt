#!/usr/bin/env python3
"""
Simple script to run the knowledge graph visualizer
"""

import subprocess
import sys
import os

def main():
    """Run the knowledge graph visualizer"""
    print("🧠 Starting ACE Knowledge Graph Visualizer...")
    
    # Check if we're in the right directory
    if not os.path.exists('ace_knowledge_graph.pkl'):
        print("❌ Error: ace_knowledge_graph.pkl not found!")
        print("Make sure you're in the lhcbAIxprt directory")
        return
    
    # Check if streamlit is available
    try:
        import streamlit
        print("✅ Streamlit available")
    except ImportError:
        print("❌ Streamlit not found. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "streamlit", "plotly", "networkx", "pandas"])
    
    # Run the visualizer
    try:
        print("🚀 Launching Streamlit app...")
        subprocess.run(["streamlit", "run", "knowledge_graph_visualizer.py"])
    except Exception as e:
        print(f"❌ Error running visualizer: {e}")
        print("Try running manually: streamlit run knowledge_graph_visualizer.py")

if __name__ == "__main__":
    main()

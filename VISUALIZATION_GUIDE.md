# 🎨 Knowledge Graph Visualization Guide

This guide explains how to visualize the ACE (Agentic Context Engineering) knowledge graph using the provided tools.

## 📋 Table of Contents

1. [Overview](#overview)
2. [Preparation](#preparation)
3. [Python Visualization](#python-visualization)
4. [Web-Based Visualization](#web-based-visualization)
5. [Understanding the Visualization](#understanding-the-visualization)
6. [Troubleshooting](#troubleshooting)

---

## 🌟 Overview

The ACE framework builds a knowledge graph that evolves based on:
- 📄 **Uploaded documents**
- 👨‍🏫 **Expert feedback** (most important!)
- 🔄 **ACE Pipeline** (Generator-Reflector-Curator)
- 📊 **User interactions**

You can visualize this knowledge graph in two ways:
1. **Python Script** - Command-line tool with NetworkX visualization
2. **Web Interface** - Interactive D3.js visualization in your browser

---

## 🛠️ Preparation

### Step 1: Build the Knowledge Graph

Before visualizing, you need to build the knowledge graph by using the ACE system:

```bash
# Start the Streamlit app
streamlit run shifter_rag_app_ace.py
```

Then:
1. **Upload documents** (PDFs, HTML, text files)
2. **Ask questions** through the chat interface
3. **Provide feedback** - Rate responses and add expert corrections
4. The knowledge graph will be saved automatically to:
   - `ace_knowledge_graph.pkl`
   - `shifter_docs_ace_ace.pkl`

### Step 2: Install Visualization Dependencies

For Python visualization:

```bash
pip install networkx matplotlib pandas
```

For web visualization:
- No installation needed! Just a web browser.

---

## 🐍 Python Visualization

### Running the Script

```bash
# Make it executable (Mac/Linux)
chmod +x visualize_knowledge_graph.py

# Run it
python3 visualize_knowledge_graph.py
```

### What It Does

The script will:
1. ✅ **Load** the knowledge graph from `.pkl` files
2. 📊 **Print statistics**:
   - Total nodes and relationships
   - Confidence distribution
   - Category breakdown
   - Usage statistics
   - Learning metrics
3. 🏆 **Show top nodes** by confidence
4. 👨‍🏫 **Display expert knowledge** nodes
5. 🎨 **Create network visualization** (`knowledge_graph.png`)
6. 💾 **Export to JSON** (`knowledge_graph.json`)
7. 💬 **Interactive mode** with commands

### Interactive Commands

Once the script loads, you can use:

```bash
> search 4-cells              # Search for nodes containing "4-cells"
> top 20                       # Show top 20 nodes by confidence
> expert                       # Show all expert knowledge
> viz                          # Create new visualization
> quit                         # Exit
```

### Output Files

- `knowledge_graph.png` - Network visualization (auto-opens on Mac)
- `knowledge_graph.json` - Exportable data for web visualization

---

## 🌐 Web-Based Visualization

### Step 1: Export to JSON

First, run the Python script to generate `knowledge_graph.json`:

```bash
python3 visualize_knowledge_graph.py
```

Or manually export from Python:

```python
from visualize_knowledge_graph import KnowledgeGraphVisualizer

viz = KnowledgeGraphVisualizer("ace_knowledge_graph.pkl")
viz.load_knowledge_graph()
viz.export_to_json("knowledge_graph.json")
```

### Step 2: Open the Web Interface

Simply open `visualize_kg_web.html` in your browser:

```bash
# Mac
open visualize_kg_web.html

# Linux
xdg-open visualize_kg_web.html

# Windows
start visualize_kg_web.html
```

### Step 3: Load the JSON

1. Click **"📁 Load JSON"** button
2. Select `knowledge_graph.json`
3. The graph will render interactively!

### Features

**Interactive Controls:**
- 🔍 **Search** - Filter nodes by content
- 🏷️ **Category Filter** - Show specific categories
- 🔄 **Reset View** - Reset zoom and pan
- 💾 **Export PNG** - Save visualization as image

**Graph Interactions:**
- **Click nodes** - View detailed information
- **Drag nodes** - Reposition nodes
- **Hover** - See quick tooltip
- **Scroll** - Zoom in/out
- **Drag background** - Pan around

**Color Legend:**
- 🔴 Red - Expert knowledge (highest confidence)
- 🔵 Blue - Extracted concepts
- 🟢 Green - ACE-generated insights
- 🟣 Purple - Updated knowledge
- 🟡 Yellow - Suggestions

**Node Size:**
- Larger nodes = Higher confidence
- Smaller nodes = Lower confidence

---

## 🎯 Understanding the Visualization

### Node Categories

| Category | Color | Source | Confidence |
|----------|-------|--------|------------|
| `expert_knowledge` | 🔴 Red | User feedback with corrections | 0.95 |
| `extracted_concept` | 🔵 Blue | ACE extraction from Q&A | 0.70 |
| `ace_add` | 🟢 Green | ACE Generator (new context) | 0.75-0.80 |
| `ace_update` | 🟠 Orange | ACE Generator (updated) | 0.70-0.85 |
| `updated_knowledge` | 🟣 Purple | Document updates | 0.90 |
| `improvement_suggestion` | 🌸 Pink | User suggestions | 0.80 |
| `visual_knowledge` | 💧 Cyan | Vision analysis | 0.70 |

### Relationships (Edges)

Arrows show how nodes are connected:
- **Word overlap** (3+ common words)
- **Expert corrections** linking to related queries
- **ACE-generated relationships** from analysis

### Confidence Scores

- **0.9-1.0** 🟢 - Expert knowledge, very reliable
- **0.7-0.9** 🟡 - Good quality, frequently used
- **0.5-0.7** 🟠 - Medium quality, needs verification
- **< 0.5** 🔴 - Low quality, review needed

---

## 🎬 Example Workflow

### 1. Start with Fresh System

```bash
streamlit run shifter_rag_app_ace.py
```

Upload some documentation:
- `problem_db.pdf`
- `ecal_manual.html`
- `shift_procedures.txt`

### 2. Ask Questions

```
User: "What should I do about 4 noisy cells in vertical pattern?"
System: "Check the documentation for ECAL issues..."
```

### 3. Provide Expert Feedback

**Rating:** 2/5 (Poor)

**Expert Correction:**
```
This is the 4-cells problem. Check ProblemDB for similar patterns, 
then restart the affected board. Monitor for 4 consecutive vertical 
noisy cells in ECAL/HCAL.
```

**Suggestions:**
```
Add specific 4-cells detection procedures to documentation
```

### 4. Visualize the Learning

```bash
python3 visualize_knowledge_graph.py
```

You'll see:
- ✅ Expert knowledge node created (confidence 0.95)
- 🔗 Linked to "4-cells", "noisy", "ECAL" concepts
- 📈 Knowledge graph grew from 10 → 15 nodes
- 🎯 Future queries about "4-cells" will use expert knowledge!

---

## 🐛 Troubleshooting

### No Knowledge Graph Found

**Problem:**
```
❌ No knowledge graph files found!
```

**Solution:**
1. Run the Streamlit app first
2. Provide at least one feedback with expert correction
3. Check for these files:
   - `ace_knowledge_graph.pkl`
   - `shifter_docs_ace_ace.pkl`

### Empty or Small Graph

**Problem:** Only a few nodes visible

**Solution:**
1. Provide more expert feedback - this is key!
2. Ask more questions through the chat
3. Upload more documents
4. The graph grows with use

### NetworkX Not Available

**Problem:**
```
⚠️  NetworkX/Matplotlib not available
```

**Solution:**
```bash
pip install networkx matplotlib pandas
```

### Web Visualization Not Loading

**Problem:** Blank page in browser

**Solution:**
1. Check browser console for errors (F12)
2. Make sure you loaded the JSON file
3. Try Chrome or Firefox (better D3.js support)
4. Check `knowledge_graph.json` exists

### Nodes Overlapping

**Problem:** Graph is too cluttered

**Solution:**
1. **Python:** Increase `k` parameter in spring_layout
2. **Web:** 
   - Use search to filter
   - Use category filter
   - Drag nodes apart
   - Zoom in on specific areas

---

## 📊 Advanced Analysis

### Finding High-Value Knowledge

```python
from visualize_knowledge_graph import KnowledgeGraphVisualizer

viz = KnowledgeGraphVisualizer()
viz.load_knowledge_graph()

# Find expert knowledge
viz.print_expert_knowledge()

# Find most-used concepts
viz.print_top_nodes(n=20)

# Search for specific topics
viz.search_nodes("4-cells")
```

### Exporting for Analysis

```python
# Export to JSON
viz.export_to_json("analysis.json")

# Then use pandas
import pandas as pd
import json

with open('analysis.json') as f:
    data = json.load(f)

# Analyze categories
df = pd.DataFrame(data['nodes'])
print(df.groupby('category')['confidence'].mean())

# Find underused high-confidence nodes
underused = df[(df['confidence'] > 0.8) & (df['usage_count'] < 5)]
print(underused[['category', 'content', 'confidence']])
```

---

## 💡 Tips for Best Results

1. **Provide Expert Corrections:**
   - This creates the highest-quality knowledge (0.95 confidence)
   - Always include specific details and procedures
   - Link to existing documentation when possible

2. **Use Descriptive Feedback:**
   - Rate responses honestly
   - Add improvement suggestions
   - Explain what was missing or incorrect

3. **Consistent Usage:**
   - The more you use the system, the better it learns
   - Repeated queries strengthen relationships
   - Old knowledge decays if unused

4. **Regular Visualization:**
   - Check knowledge growth weekly
   - Identify gaps in coverage
   - Find underused high-value knowledge

5. **Clean Up:**
   - Low confidence nodes (< 0.3) are automatically pruned
   - Old nodes (> 90 days unused) decay
   - Contradictions are flagged for review

---

## 🎯 What Success Looks Like

After a few weeks of use, you should see:

✅ **10-50+ nodes** from expert feedback
✅ **High confidence scores** (avg > 0.7)
✅ **Dense relationships** (3-5 connections per node)
✅ **Category diversity** (5+ categories represented)
✅ **High usage counts** on key concepts
✅ **Improved response accuracy** (80%+ positive feedback)

---

## 🔗 Related Files

- `ace_framework.py` - Core ACE implementation
- `shifter_rag_app_ace.py` - Main Streamlit application
- `ACE_README.md` - Comprehensive ACE documentation
- `test_ace_setup.py` - Setup verification script

---

## 📚 Further Reading

- [ACE Framework Documentation](ACE_README.md)
- [NetworkX Documentation](https://networkx.org/)
- [D3.js Force Layout](https://d3js.org/d3-force)

---

**Need Help?**

If you encounter issues not covered here:
1. Check the console/terminal for error messages
2. Review the ACE_README.md for system details
3. Ensure all dependencies are installed
4. Try the web visualization if Python fails (or vice versa)

Happy visualizing! 🎨


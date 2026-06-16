#!/usr/bin/env python3
"""
Simple Knowledge Graph Visualizer for LHCb AI Expert System
Works with existing dependencies
"""

import pickle
import json
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

def load_knowledge_graph(kg_path="ace_knowledge_graph.pkl"):
    """Load knowledge graph data"""
    try:
        with open(kg_path, 'rb') as f:
            data = pickle.load(f)
        kg = data.get('knowledge_graph', {})
        print(f"✅ Loaded knowledge graph with {len(kg)} nodes")
        return kg, data
    except Exception as e:
        print(f"❌ Error loading knowledge graph: {e}")
        return {}, {}

def analyze_knowledge_graph(kg):
    """Analyze knowledge graph structure"""
    if not kg:
        return
    
    print("\n" + "="*60)
    print("🧠 KNOWLEDGE GRAPH ANALYSIS")
    print("="*60)
    
    # Basic statistics
    print(f"📊 Total Nodes: {len(kg)}")
    
    # Categories
    categories = [node.category for node in kg.values()]
    cat_counts = Counter(categories)
    print(f"📂 Categories: {dict(cat_counts)}")
    
    # Confidence statistics
    confidences = [node.confidence for node in kg.values()]
    print(f"🎯 Confidence Range: {min(confidences):.2f} - {max(confidences):.2f}")
    print(f"📈 Average Confidence: {np.mean(confidences):.2f}")
    
    # Usage statistics
    usage_counts = [node.usage_count for node in kg.values()]
    print(f"🔄 Total Usage: {sum(usage_counts)}")
    print(f"📊 Average Usage: {np.mean(usage_counts):.2f}")
    
    # Relationships
    total_relationships = sum(len(node.relationships) for node in kg.values())
    print(f"🔗 Total Relationships: {total_relationships}")
    
    return {
        'total_nodes': len(kg),
        'categories': dict(cat_counts),
        'avg_confidence': np.mean(confidences),
        'total_usage': sum(usage_counts),
        'total_relationships': total_relationships
    }

def create_category_visualization(kg):
    """Create category distribution visualization"""
    if not kg:
        return
    
    categories = [node.category for node in kg.values()]
    cat_counts = Counter(categories)
    
    # Create pie chart
    plt.figure(figsize=(10, 8))
    plt.pie(cat_counts.values(), labels=cat_counts.keys(), autopct='%1.1f%%', startangle=90)
    plt.title('Knowledge Graph Categories Distribution', fontsize=16, fontweight='bold')
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('kg_categories.png', dpi=300, bbox_inches='tight')
    print("✅ Category distribution saved as 'kg_categories.png'")
    plt.close()

def create_confidence_visualization(kg):
    """Create confidence distribution visualization"""
    if not kg:
        return
    
    # Group by category
    cat_confidence = defaultdict(list)
    for node in kg.values():
        cat_confidence[node.category].append(node.confidence)
    
    # Create box plot
    plt.figure(figsize=(12, 8))
    categories = list(cat_confidence.keys())
    confidences = [cat_confidence[cat] for cat in categories]
    
    plt.boxplot(confidences, labels=categories)
    plt.title('Confidence Distribution by Category', fontsize=16, fontweight='bold')
    plt.xlabel('Category')
    plt.ylabel('Confidence Score')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('kg_confidence.png', dpi=300, bbox_inches='tight')
    print("✅ Confidence distribution saved as 'kg_confidence.png'")
    plt.close()

def create_usage_visualization(kg):
    """Create usage count visualization"""
    if not kg:
        return
    
    usage_counts = [node.usage_count for node in kg.values()]
    
    plt.figure(figsize=(12, 6))
    plt.hist(usage_counts, bins=20, alpha=0.7, edgecolor='black')
    plt.title('Usage Count Distribution', fontsize=16, fontweight='bold')
    plt.xlabel('Usage Count')
    plt.ylabel('Number of Nodes')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('kg_usage.png', dpi=300, bbox_inches='tight')
    print("✅ Usage distribution saved as 'kg_usage.png'")
    plt.close()

def create_timeline_visualization(kg):
    """Create knowledge growth timeline"""
    if not kg:
        return
    
    # Group by creation date
    nodes_by_date = defaultdict(int)
    for node in kg.values():
        date_key = node.created_at.strftime("%Y-%m-%d")
        nodes_by_date[date_key] += 1
    
    if not nodes_by_date:
        return
    
    dates = sorted(nodes_by_date.keys())
    cumulative = []
    total = 0
    for date in dates:
        total += nodes_by_date[date]
        cumulative.append(total)
    
    plt.figure(figsize=(14, 8))
    plt.plot(dates, cumulative, marker='o', linewidth=2, markersize=6)
    plt.title('Knowledge Graph Growth Over Time', fontsize=16, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Nodes')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('kg_timeline.png', dpi=300, bbox_inches='tight')
    print("✅ Timeline saved as 'kg_timeline.png'")
    plt.close()

def export_node_details(kg):
    """Export detailed node information"""
    if not kg:
        return
    
    nodes_data = []
    for node_id, node in kg.items():
        nodes_data.append({
            'id': node_id,
            'content': node.content[:200] + "..." if len(node.content) > 200 else node.content,
            'category': node.category,
            'confidence': node.confidence,
            'usage_count': node.usage_count,
            'relationship_count': len(node.relationships),
            'created_at': node.created_at.isoformat(),
            'relationships': node.relationships
        })
    
    # Save as JSON
    with open('kg_nodes_export.json', 'w') as f:
        json.dump(nodes_data, f, indent=2)
    print("✅ Node details exported as 'kg_nodes_export.json'")
    
    # Create summary report
    with open('kg_summary_report.txt', 'w') as f:
        f.write("ACE KNOWLEDGE GRAPH SUMMARY REPORT\n")
        f.write("="*50 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Nodes: {len(kg)}\n\n")
        
        # Category breakdown
        categories = [node.category for node in kg.values()]
        cat_counts = Counter(categories)
        f.write("CATEGORY BREAKDOWN:\n")
        for cat, count in cat_counts.items():
            f.write(f"  {cat}: {count} nodes\n")
        f.write("\n")
        
        # Top nodes by usage
        top_nodes = sorted(kg.items(), key=lambda x: x[1].usage_count, reverse=True)[:10]
        f.write("TOP 10 NODES BY USAGE:\n")
        for node_id, node in top_nodes:
            f.write(f"  {node_id}: {node.usage_count} uses ({node.category})\n")
        f.write("\n")
        
        # High confidence nodes
        high_conf_nodes = [node for node in kg.values() if node.confidence >= 0.9]
        f.write(f"HIGH CONFIDENCE NODES (≥0.9): {len(high_conf_nodes)}\n")
        for node in high_conf_nodes[:5]:
            f.write(f"  {node.id}: {node.confidence:.2f} ({node.category})\n")
    
    print("✅ Summary report saved as 'kg_summary_report.txt'")

def main():
    """Main visualization function"""
    print("🧠 ACE Knowledge Graph Visualizer")
    print("="*50)
    
    # Load data
    kg, data = load_knowledge_graph()
    
    if not kg:
        print("❌ No knowledge graph data found!")
        return
    
    # Analyze
    stats = analyze_knowledge_graph(kg)
    
    # Create visualizations
    print("\n🎨 Creating visualizations...")
    create_category_visualization(kg)
    create_confidence_visualization(kg)
    create_usage_visualization(kg)
    create_timeline_visualization(kg)
    
    # Export data
    print("\n📊 Exporting data...")
    export_node_details(kg)
    
    print("\n🎉 Visualization complete!")
    print("📁 Generated files:")
    print("  - kg_categories.png (category distribution)")
    print("  - kg_confidence.png (confidence by category)")
    print("  - kg_usage.png (usage distribution)")
    print("  - kg_timeline.png (growth over time)")
    print("  - kg_nodes_export.json (detailed node data)")
    print("  - kg_summary_report.txt (summary report)")

if __name__ == "__main__":
    main()


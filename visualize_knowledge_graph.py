#!/usr/bin/env python3
"""
Knowledge Graph Visualization Tool for ACE Framework

This script visualizes the knowledge graph built by the ACE system,
showing nodes, relationships, confidence scores, and learning patterns.
"""

import pickle
import os
import sys
from datetime import datetime
from collections import defaultdict, Counter
import json

# Try to import visualization libraries
try:
    import networkx as nx
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    print("⚠️  NetworkX/Matplotlib not available. Install with: pip install networkx matplotlib")

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


class KnowledgeGraphVisualizer:
    """Visualize and analyze the ACE knowledge graph"""
    
    def __init__(self, kg_file="ace_knowledge_graph.pkl"):
        self.kg_file = kg_file
        self.knowledge_graph = {}
        self.relationships = defaultdict(list)
        self.learning_metrics = None
        self.loaded = False
        
    def load_knowledge_graph(self):
        """Load knowledge graph from pickle file"""
        if not os.path.exists(self.kg_file):
            print(f"❌ Knowledge graph file not found: {self.kg_file}")
            print("\n💡 Tip: Run the Streamlit app first and provide some feedback to build the knowledge graph.")
            return False
        
        try:
            with open(self.kg_file, 'rb') as f:
                data = pickle.load(f)
            
            # Handle different data structures
            if isinstance(data, dict):
                if 'knowledge_graph' in data:
                    # New format
                    self.knowledge_graph = data.get('knowledge_graph', {})
                    self.relationships = defaultdict(list, data.get('relationships', {}))
                    self.learning_metrics = data.get('learning_metrics', None)
                else:
                    # Old format (direct knowledge graph)
                    self.knowledge_graph = data
            
            self.loaded = True
            print(f"✅ Loaded knowledge graph from {self.kg_file}")
            print(f"   📊 Nodes: {len(self.knowledge_graph)}")
            print(f"   🔗 Relationships: {sum(len(v) for v in self.relationships.values())}")
            return True
            
        except Exception as e:
            print(f"❌ Error loading knowledge graph: {e}")
            return False
    
    def print_summary(self):
        """Print summary statistics of the knowledge graph"""
        if not self.loaded:
            print("❌ Knowledge graph not loaded!")
            return
        
        print("\n" + "="*70)
        print("📊 KNOWLEDGE GRAPH SUMMARY")
        print("="*70)
        
        # Basic stats
        print(f"\n📈 Basic Statistics:")
        print(f"   • Total Nodes: {len(self.knowledge_graph)}")
        print(f"   • Total Relationships: {sum(len(v) for v in self.relationships.values())}")
        
        # Category breakdown
        categories = Counter()
        confidence_scores = []
        usage_counts = []
        
        for node_id, node in self.knowledge_graph.items():
            # Handle both ContextNode objects and dicts
            if isinstance(node, dict):
                category = node.get('category', 'unknown')
                confidence = node.get('confidence', 0)
                usage = node.get('usage_count', 0)
            else:
                category = getattr(node, 'category', 'unknown')
                confidence = getattr(node, 'confidence', 0)
                usage = getattr(node, 'usage_count', 0)
            
            categories[category] += 1
            confidence_scores.append(confidence)
            usage_counts.append(usage)
        
        print(f"\n📂 Categories:")
        for category, count in categories.most_common():
            print(f"   • {category}: {count} nodes")
        
        # Confidence distribution
        if confidence_scores:
            avg_confidence = sum(confidence_scores) / len(confidence_scores)
            high_confidence = sum(1 for c in confidence_scores if c >= 0.8)
            med_confidence = sum(1 for c in confidence_scores if 0.5 <= c < 0.8)
            low_confidence = sum(1 for c in confidence_scores if c < 0.5)
            
            print(f"\n🎯 Confidence Distribution:")
            print(f"   • Average: {avg_confidence:.3f}")
            print(f"   • High (≥0.8): {high_confidence} nodes")
            print(f"   • Medium (0.5-0.8): {med_confidence} nodes")
            print(f"   • Low (<0.5): {low_confidence} nodes")
        
        # Usage statistics
        if usage_counts:
            total_usage = sum(usage_counts)
            avg_usage = total_usage / len(usage_counts)
            most_used = max(usage_counts)
            
            print(f"\n📊 Usage Statistics:")
            print(f"   • Total accesses: {total_usage}")
            print(f"   • Average per node: {avg_usage:.2f}")
            print(f"   • Most accessed: {most_used} times")
        
        # Learning metrics
        if self.learning_metrics:
            print(f"\n🧠 Learning Metrics:")
            metrics = self.learning_metrics
            if isinstance(metrics, dict):
                print(f"   • Total Interactions: {metrics.get('total_interactions', 0)}")
                print(f"   • Positive Feedback: {metrics.get('positive_feedback', 0)}")
                print(f"   • Negative Feedback: {metrics.get('negative_feedback', 0)}")
                print(f"   • Accuracy: {metrics.get('accuracy_improvement', 0):.2%}")
                print(f"   • Knowledge Growth Rate: {metrics.get('knowledge_growth_rate', 0):.3f}")
            else:
                print(f"   • Total Interactions: {getattr(metrics, 'total_interactions', 0)}")
                print(f"   • Positive Feedback: {getattr(metrics, 'positive_feedback', 0)}")
                print(f"   • Accuracy: {getattr(metrics, 'accuracy_improvement', 0):.2%}")
    
    def print_top_nodes(self, n=10):
        """Print top N nodes by confidence, usage, or feedback score"""
        if not self.loaded:
            print("❌ Knowledge graph not loaded!")
            return
        
        print("\n" + "="*70)
        print(f"🏆 TOP {n} NODES BY CONFIDENCE")
        print("="*70)
        
        # Convert nodes to list with scores
        nodes_with_scores = []
        for node_id, node in self.knowledge_graph.items():
            if isinstance(node, dict):
                confidence = node.get('confidence', 0)
                category = node.get('category', 'unknown')
                content = node.get('content', '')
                usage = node.get('usage_count', 0)
            else:
                confidence = getattr(node, 'confidence', 0)
                category = getattr(node, 'category', 'unknown')
                content = getattr(node, 'content', '')
                usage = getattr(node, 'usage_count', 0)
            
            nodes_with_scores.append({
                'id': node_id,
                'confidence': confidence,
                'category': category,
                'content': content,
                'usage': usage
            })
        
        # Sort by confidence
        nodes_with_scores.sort(key=lambda x: x['confidence'], reverse=True)
        
        for i, node_info in enumerate(nodes_with_scores[:n], 1):
            print(f"\n{i}. [{node_info['category']}] (Confidence: {node_info['confidence']:.3f}, Used: {node_info['usage']}x)")
            content_preview = node_info['content'][:150]
            if len(node_info['content']) > 150:
                content_preview += "..."
            print(f"   {content_preview}")
    
    def print_expert_knowledge(self):
        """Print all expert knowledge nodes"""
        if not self.loaded:
            print("❌ Knowledge graph not loaded!")
            return
        
        expert_nodes = []
        for node_id, node in self.knowledge_graph.items():
            if isinstance(node, dict):
                category = node.get('category', '')
            else:
                category = getattr(node, 'category', '')
            
            if 'expert' in category.lower():
                if isinstance(node, dict):
                    expert_nodes.append({
                        'id': node_id,
                        'content': node.get('content', ''),
                        'confidence': node.get('confidence', 0),
                        'created_at': node.get('created_at', 'unknown')
                    })
                else:
                    expert_nodes.append({
                        'id': node_id,
                        'content': getattr(node, 'content', ''),
                        'confidence': getattr(node, 'confidence', 0),
                        'created_at': getattr(node, 'created_at', 'unknown')
                    })
        
        print("\n" + "="*70)
        print(f"👨‍🏫 EXPERT KNOWLEDGE ({len(expert_nodes)} nodes)")
        print("="*70)
        
        if not expert_nodes:
            print("\n⚠️  No expert knowledge found yet.")
            print("   Provide expert corrections through the feedback system to add expert knowledge!")
            return
        
        for i, node in enumerate(expert_nodes, 1):
            print(f"\n{i}. [Confidence: {node['confidence']:.3f}]")
            print(f"   Content: {node['content']}")
            print(f"   Created: {node['created_at']}")
    
    def visualize_graph(self, output_file="knowledge_graph.png"):
        """Create a network visualization of the knowledge graph"""
        if not NETWORKX_AVAILABLE:
            print("❌ NetworkX/Matplotlib not available for visualization")
            print("   Install with: pip install networkx matplotlib")
            return
        
        if not self.loaded:
            print("❌ Knowledge graph not loaded!")
            return
        
        print(f"\n📊 Creating network visualization...")
        
        # Create directed graph
        G = nx.DiGraph()
        
        # Add nodes with attributes
        for node_id, node in self.knowledge_graph.items():
            if isinstance(node, dict):
                category = node.get('category', 'unknown')
                confidence = node.get('confidence', 0)
            else:
                category = getattr(node, 'category', 'unknown')
                confidence = getattr(node, 'confidence', 0)
            
            G.add_node(node_id, category=category, confidence=confidence)
        
        # Add edges from relationships
        for source, targets in self.relationships.items():
            for target in targets:
                if source in G.nodes and target in G.nodes:
                    G.add_edge(source, target)
        
        # Create figure
        plt.figure(figsize=(16, 12))
        
        # Layout
        if len(G.nodes) > 50:
            pos = nx.spring_layout(G, k=2, iterations=50)
        else:
            pos = nx.spring_layout(G, k=3, iterations=100)
        
        # Color nodes by category
        categories = set()
        for node in G.nodes:
            categories.add(G.nodes[node]['category'])
        
        category_colors = {
            'expert_knowledge': '#FF6B6B',
            'extracted_concept': '#4ECDC4',
            'ace_add': '#95E1D3',
            'ace_update': '#F38181',
            'updated_knowledge': '#AA96DA',
            'improvement_suggestion': '#FCBAD3',
            'visual_knowledge': '#A8D8EA',
        }
        
        # Default colors for unknown categories
        default_colors = ['#B8E994', '#F8B500', '#78E08F', '#60A3BC']
        
        for i, cat in enumerate(categories):
            if cat not in category_colors:
                category_colors[cat] = default_colors[i % len(default_colors)]
        
        # Draw nodes by category
        for category in categories:
            nodelist = [n for n in G.nodes if G.nodes[n]['category'] == category]
            confidences = [G.nodes[n]['confidence'] for n in nodelist]
            
            nx.draw_networkx_nodes(
                G, pos,
                nodelist=nodelist,
                node_color=category_colors[category],
                node_size=[500 + c*1000 for c in confidences],  # Size based on confidence
                alpha=0.8,
                label=category
            )
        
        # Draw edges
        nx.draw_networkx_edges(
            G, pos,
            edge_color='gray',
            width=0.5,
            alpha=0.3,
            arrows=True,
            arrowsize=10,
            connectionstyle='arc3,rad=0.1'
        )
        
        plt.title("ACE Knowledge Graph\n(Node size = confidence, Color = category)", 
                 fontsize=16, fontweight='bold')
        plt.legend(loc='upper left', fontsize=10)
        plt.axis('off')
        plt.tight_layout()
        
        # Save
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✅ Visualization saved to: {output_file}")
        
        # Try to open the image
        try:
            import subprocess
            subprocess.run(['open', output_file])
        except:
            pass
    
    def export_to_json(self, output_file="knowledge_graph.json"):
        """Export knowledge graph to JSON format"""
        if not self.loaded:
            print("❌ Knowledge graph not loaded!")
            return
        
        export_data = {
            'nodes': [],
            'relationships': [],
            'metadata': {
                'total_nodes': len(self.knowledge_graph),
                'total_relationships': sum(len(v) for v in self.relationships.values()),
                'exported_at': datetime.now().isoformat()
            }
        }
        
        # Export nodes
        for node_id, node in self.knowledge_graph.items():
            if isinstance(node, dict):
                node_data = node.copy()
            else:
                node_data = {
                    'id': node_id,
                    'content': getattr(node, 'content', ''),
                    'category': getattr(node, 'category', ''),
                    'confidence': getattr(node, 'confidence', 0),
                    'source': getattr(node, 'source', ''),
                    'usage_count': getattr(node, 'usage_count', 0),
                }
            
            # Convert datetime objects to strings
            for key, value in node_data.items():
                if isinstance(value, datetime):
                    node_data[key] = value.isoformat()
            
            export_data['nodes'].append(node_data)
        
        # Export relationships
        for source, targets in self.relationships.items():
            for target in targets:
                export_data['relationships'].append({
                    'source': source,
                    'target': target
                })
        
        # Save to JSON
        with open(output_file, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"✅ Exported to JSON: {output_file}")
    
    def search_nodes(self, query):
        """Search for nodes containing a query string"""
        if not self.loaded:
            print("❌ Knowledge graph not loaded!")
            return
        
        query_lower = query.lower()
        matches = []
        
        for node_id, node in self.knowledge_graph.items():
            if isinstance(node, dict):
                content = node.get('content', '').lower()
                category = node.get('category', '')
                confidence = node.get('confidence', 0)
            else:
                content = getattr(node, 'content', '').lower()
                category = getattr(node, 'category', '')
                confidence = getattr(node, 'confidence', 0)
            
            if query_lower in content or query_lower in category.lower():
                matches.append({
                    'id': node_id,
                    'category': category,
                    'confidence': confidence,
                    'content': content
                })
        
        print(f"\n🔍 Search Results for '{query}': {len(matches)} matches")
        print("="*70)
        
        for i, match in enumerate(matches[:10], 1):
            print(f"\n{i}. [{match['category']}] (Confidence: {match['confidence']:.3f})")
            content_preview = match['content'][:200]
            if len(match['content']) > 200:
                content_preview += "..."
            print(f"   {content_preview}")
        
        if len(matches) > 10:
            print(f"\n   ... and {len(matches) - 10} more matches")


def main():
    """Main function"""
    print("\n" + "="*70)
    print("🧠 ACE KNOWLEDGE GRAPH VISUALIZER")
    print("="*70)
    
    # Check for knowledge graph files
    kg_files = [
        "ace_knowledge_graph.pkl",
        "shifter_docs_ace_ace.pkl",
        "shifter_docs_vision_ace.pkl"
    ]
    
    kg_file = None
    for file in kg_files:
        if os.path.exists(file):
            kg_file = file
            break
    
    if not kg_file:
        print(f"\n❌ No knowledge graph files found!")
        print(f"   Looked for: {', '.join(kg_files)}")
        print(f"\n💡 Tip: Run the Streamlit app and provide some feedback first:")
        print(f"   streamlit run shifter_rag_app_ace.py")
        return
    
    # Create visualizer
    viz = KnowledgeGraphVisualizer(kg_file)
    
    if not viz.load_knowledge_graph():
        return
    
    # Print summary
    viz.print_summary()
    
    # Print top nodes
    viz.print_top_nodes(n=5)
    
    # Print expert knowledge
    viz.print_expert_knowledge()
    
    # Create visualization
    if NETWORKX_AVAILABLE and len(viz.knowledge_graph) > 0:
        viz.visualize_graph()
    
    # Export to JSON
    viz.export_to_json()
    
    # Interactive mode
    print("\n" + "="*70)
    print("💬 INTERACTIVE MODE")
    print("="*70)
    print("\nCommands:")
    print("  search <query>  - Search for nodes")
    print("  top <n>         - Show top N nodes")
    print("  expert          - Show expert knowledge")
    print("  viz             - Create visualization")
    print("  quit            - Exit")
    
    while True:
        try:
            cmd = input("\n> ").strip()
            
            if not cmd:
                continue
            
            if cmd.lower() in ['quit', 'exit', 'q']:
                break
            
            parts = cmd.split(maxsplit=1)
            command = parts[0].lower()
            
            if command == 'search' and len(parts) > 1:
                viz.search_nodes(parts[1])
            elif command == 'top':
                n = int(parts[1]) if len(parts) > 1 else 10
                viz.print_top_nodes(n)
            elif command == 'expert':
                viz.print_expert_knowledge()
            elif command == 'viz':
                viz.visualize_graph()
            else:
                print("❌ Unknown command")
        
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\n✅ Done!")


if __name__ == "__main__":
    main()


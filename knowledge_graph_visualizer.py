#!/usr/bin/env python3
"""
Knowledge Graph Visualizer for LHCb AI Expert System
Creates interactive visualizations of the ACE knowledge graph
"""

import pickle
import json
import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime
import streamlit as st
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

class KnowledgeGraphVisualizer:
    """Interactive knowledge graph visualization for ACE system"""
    
    def __init__(self, kg_path="ace_knowledge_graph.pkl"):
        self.kg_path = kg_path
        self.data = None
        self.kg = {}
        self.load_data()
    
    def load_data(self):
        """Load knowledge graph data"""
        try:
            with open(self.kg_path, 'rb') as f:
                self.data = pickle.load(f)
            self.kg = self.data.get('knowledge_graph', {})
            print(f"✅ Loaded knowledge graph with {len(self.kg)} nodes")
        except Exception as e:
            print(f"❌ Error loading knowledge graph: {e}")
            self.kg = {}
    
    def create_network_graph(self):
        """Create NetworkX graph from knowledge graph"""
        G = nx.Graph()
        
        # Add nodes
        for node_id, node in self.kg.items():
            G.add_node(
                node_id,
                content=node.content[:50] + "..." if len(node.content) > 50 else node.content,
                category=node.category,
                confidence=node.confidence,
                usage_count=node.usage_count,
                created_at=node.created_at
            )
        
        # Add edges based on relationships
        for node_id, node in self.kg.items():
            for related_id in node.relationships:
                if related_id in self.kg:
                    G.add_edge(node_id, related_id)
        
        return G
    
    def plot_network_overview(self):
        """Create network overview visualization"""
        G = self.create_network_graph()
        
        if len(G.nodes()) == 0:
            print("No nodes in knowledge graph")
            return None
        
        # Create layout
        pos = nx.spring_layout(G, k=3, iterations=50)
        
        # Color nodes by category
        categories = set(node['category'] for node in G.nodes.values())
        color_map = plt.cm.Set3(np.linspace(0, 1, len(categories)))
        category_colors = dict(zip(categories, color_map))
        
        # Create figure
        plt.figure(figsize=(15, 12))
        
        # Draw nodes
        for category in categories:
            nodes = [n for n, d in G.nodes(data=True) if d['category'] == category]
            if nodes:
                nx.draw_networkx_nodes(
                    G, pos, nodelist=nodes,
                    node_color=[category_colors[category]],
                    node_size=300,
                    alpha=0.8,
                    label=category
                )
        
        # Draw edges
        nx.draw_networkx_edges(G, pos, alpha=0.5, width=1)
        
        # Draw labels (abbreviated)
        labels = {n: n[:8] + "..." if len(n) > 8 else n for n in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels, font_size=8)
        
        plt.title("ACE Knowledge Graph Network", fontsize=16, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.axis('off')
        plt.tight_layout()
        
        return plt.gcf()
    
    def create_interactive_plotly_graph(self):
        """Create interactive Plotly network visualization"""
        G = self.create_network_graph()
        
        if len(G.nodes()) == 0:
            return None
        
        # Get positions
        pos = nx.spring_layout(G, k=3, iterations=50)
        
        # Prepare data for Plotly
        edge_x = []
        edge_y = []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        # Create edge trace
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=2, color='#888'),
            hoverinfo='none',
            mode='lines'
        )
        
        # Prepare node data
        node_x = []
        node_y = []
        node_text = []
        node_hovertext = []
        node_colors = []
        node_sizes = []
        
        categories = list(set(node['category'] for node in G.nodes.values()))
        category_colors = px.colors.qualitative.Set3[:len(categories)]
        cat_color_map = dict(zip(categories, category_colors))
        
        for node_id, data in G.nodes(data=True):
            x, y = pos[node_id]
            node_x.append(x)
            node_y.append(y)
            node_text.append(node_id[:10] + "..." if len(node_id) > 10 else node_id)
            node_hovertext.append(
                f"ID: {node_id}<br>"
                f"Category: {data['category']}<br>"
                f"Confidence: {data['confidence']:.2f}<br>"
                f"Usage: {data['usage_count']}<br>"
                f"Content: {data['content']}"
            )
            node_colors.append(cat_color_map[data['category']])
            node_sizes.append(max(10, min(30, data['usage_count'] * 2 + 10)))
        
        # Create node trace
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            hoverinfo='text',
            hovertext=node_hovertext,
            text=node_text,
            textposition="middle center",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(width=2, color='white'),
                opacity=0.8
            )
        )
        
        # Create figure
        fig = go.Figure(data=[edge_trace, node_trace],
                       layout=go.Layout(
                           title='ACE Knowledge Graph - Interactive Network',
                           titlefont_size=16,
                           showlegend=False,
                           hovermode='closest',
                           margin=dict(b=20,l=5,r=5,t=40),
                           annotations=[ dict(
                               text="Hover over nodes for details",
                               showarrow=False,
                               xref="paper", yref="paper",
                               x=0.005, y=-0.002,
                               xanchor='left', yanchor='bottom',
                               font=dict(color='gray', size=12)
                           )],
                           xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           plot_bgcolor='white'
                       ))
        
        return fig
    
    def create_category_analysis(self):
        """Create category distribution analysis"""
        if not self.kg:
            return None
        
        # Category distribution
        categories = [node.category for node in self.kg.values()]
        cat_counts = Counter(categories)
        
        # Confidence by category
        cat_confidence = defaultdict(list)
        for node in self.kg.values():
            cat_confidence[node.category].append(node.confidence)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Category Distribution', 'Confidence by Category', 
                           'Usage Count Distribution', 'Knowledge Growth Over Time'),
            specs=[[{"type": "pie"}, {"type": "box"}],
                   [{"type": "histogram"}, {"type": "scatter"}]]
        )
        
        # Category distribution pie chart
        fig.add_trace(
            go.Pie(labels=list(cat_counts.keys()), values=list(cat_counts.values()),
                   name="Categories"),
            row=1, col=1
        )
        
        # Confidence by category box plot
        for category, confidences in cat_confidence.items():
            fig.add_trace(
                go.Box(y=confidences, name=category, boxpoints='all'),
                row=1, col=2
            )
        
        # Usage count histogram
        usage_counts = [node.usage_count for node in self.kg.values()]
        fig.add_trace(
            go.Histogram(x=usage_counts, name="Usage Counts"),
            row=2, col=1
        )
        
        # Knowledge growth over time (simplified)
        creation_dates = [node.created_at for node in self.kg.values()]
        creation_dates.sort()
        cumulative_nodes = list(range(1, len(creation_dates) + 1))
        
        fig.add_trace(
            go.Scatter(x=creation_dates, y=cumulative_nodes, 
                      mode='lines+markers', name="Knowledge Growth"),
            row=2, col=2
        )
        
        fig.update_layout(height=800, showlegend=False, 
                         title_text="ACE Knowledge Graph Analytics")
        
        return fig
    
    def create_streamlit_app(self):
        """Create Streamlit visualization app"""
        st.set_page_config(
            page_title="ACE Knowledge Graph Visualizer",
            page_icon="🧠",
            layout="wide"
        )
        
        st.title("🧠 ACE Knowledge Graph Visualizer")
        st.markdown("Interactive visualization of the Autonomous Context Engineering knowledge graph")
        
        if not self.kg:
            st.error("No knowledge graph data found!")
            return
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Nodes", len(self.kg))
        with col2:
            categories = set(node.category for node in self.kg.values())
            st.metric("Categories", len(categories))
        with col3:
            avg_confidence = np.mean([node.confidence for node in self.kg.values()])
            st.metric("Avg Confidence", f"{avg_confidence:.2f}")
        with col4:
            total_usage = sum(node.usage_count for node in self.kg.values())
            st.metric("Total Usage", total_usage)
        
        # Tabs
        tab1, tab2, tab3, tab4 = st.tabs(["🌐 Network Graph", "📊 Analytics", "🔍 Node Explorer", "📈 Growth Metrics"])
        
        with tab1:
            st.subheader("Interactive Network Visualization")
            fig = self.create_interactive_plotly_graph()
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No network data available")
        
        with tab2:
            st.subheader("Knowledge Graph Analytics")
            analytics_fig = self.create_category_analysis()
            if analytics_fig:
                st.plotly_chart(analytics_fig, use_container_width=True)
        
        with tab3:
            st.subheader("Node Explorer")
            
            # Node search and filter
            search_term = st.text_input("Search nodes", "")
            category_filter = st.selectbox("Filter by category", ["All"] + list(categories))
            
            # Filter nodes
            filtered_nodes = []
            for node_id, node in self.kg.items():
                if search_term and search_term.lower() not in node.content.lower():
                    continue
                if category_filter != "All" and node.category != category_filter:
                    continue
                filtered_nodes.append((node_id, node))
            
            # Display nodes
            for node_id, node in filtered_nodes[:20]:  # Limit to 20 for performance
                with st.expander(f"🔗 {node_id[:20]}... ({node.category})"):
                    st.write(f"**Content:** {node.content}")
                    st.write(f"**Confidence:** {node.confidence:.2f}")
                    st.write(f"**Usage Count:** {node.usage_count}")
                    st.write(f"**Created:** {node.created_at}")
                    st.write(f"**Relationships:** {len(node.relationships)}")
        
        with tab4:
            st.subheader("Knowledge Growth Metrics")
            
            # Create growth data
            nodes_by_date = defaultdict(int)
            for node in self.kg.values():
                date_key = node.created_at.strftime("%Y-%m-%d")
                nodes_by_date[date_key] += 1
            
            if nodes_by_date:
                dates = sorted(nodes_by_date.keys())
                cumulative = []
                total = 0
                for date in dates:
                    total += nodes_by_date[date]
                    cumulative.append(total)
                
                growth_df = pd.DataFrame({
                    'Date': dates,
                    'New Nodes': [nodes_by_date[d] for d in dates],
                    'Cumulative': cumulative
                })
                
                st.line_chart(growth_df.set_index('Date'))
                
                # Category growth
                st.subheader("Growth by Category")
                cat_growth = defaultdict(lambda: defaultdict(int))
                for node in self.kg.values():
                    date_key = node.created_at.strftime("%Y-%m-%d")
                    cat_growth[node.category][date_key] += 1
                
                for category in categories:
                    cat_data = cat_growth[category]
                    if cat_data:
                        cat_df = pd.DataFrame(list(cat_data.items()), columns=['Date', 'Count'])
                        cat_df = cat_df.sort_values('Date')
                        st.write(f"**{category}:**")
                        st.line_chart(cat_df.set_index('Date'))
    
    def export_graph_data(self, format='json'):
        """Export knowledge graph data in various formats"""
        if format == 'json':
            export_data = {
                'nodes': [
                    {
                        'id': node_id,
                        'content': node.content,
                        'category': node.category,
                        'confidence': node.confidence,
                        'usage_count': node.usage_count,
                        'relationships': node.relationships,
                        'created_at': node.created_at.isoformat()
                    }
                    for node_id, node in self.kg.items()
                ],
                'metadata': {
                    'total_nodes': len(self.kg),
                    'categories': list(set(node.category for node in self.kg.values())),
                    'export_date': datetime.now().isoformat()
                }
            }
            return json.dumps(export_data, indent=2)
        
        elif format == 'csv':
            rows = []
            for node_id, node in self.kg.items():
                rows.append({
                    'id': node_id,
                    'content': node.content,
                    'category': node.category,
                    'confidence': node.confidence,
                    'usage_count': node.usage_count,
                    'relationship_count': len(node.relationships),
                    'created_at': node.created_at.isoformat()
                })
            df = pd.DataFrame(rows)
            return df.to_csv(index=False)
        
        return None

def main():
    """Main function to run the visualizer"""
    print("🧠 ACE Knowledge Graph Visualizer")
    print("=" * 50)
    
    # Initialize visualizer
    viz = KnowledgeGraphVisualizer()
    
    if not viz.kg:
        print("❌ No knowledge graph data found!")
        return
    
    print(f"✅ Loaded {len(viz.kg)} knowledge nodes")
    
    # Show basic statistics
    categories = set(node.category for node in viz.kg.values())
    print(f"📊 Categories: {', '.join(categories)}")
    print(f"📈 Average confidence: {np.mean([node.confidence for node in viz.kg.values()]):.2f}")
    print(f"🔄 Total usage: {sum(node.usage_count for node in viz.kg.values())}")
    
    # Create visualizations
    print("\n🎨 Creating visualizations...")
    
    # Network overview
    network_fig = viz.plot_network_overview()
    if network_fig:
        network_fig.savefig('knowledge_graph_network.png', dpi=300, bbox_inches='tight')
        print("✅ Network graph saved as 'knowledge_graph_network.png'")
    
    # Interactive plotly graph
    interactive_fig = viz.create_interactive_plotly_graph()
    if interactive_fig:
        interactive_fig.write_html('knowledge_graph_interactive.html')
        print("✅ Interactive graph saved as 'knowledge_graph_interactive.html'")
    
    # Analytics
    analytics_fig = viz.create_category_analysis()
    if analytics_fig:
        analytics_fig.write_html('knowledge_graph_analytics.html')
        print("✅ Analytics saved as 'knowledge_graph_analytics.html'")
    
    # Export data
    json_data = viz.export_graph_data('json')
    if json_data:
        with open('knowledge_graph_export.json', 'w') as f:
            f.write(json_data)
        print("✅ Data exported as 'knowledge_graph_export.json'")
    
    print("\n🎉 Visualization complete!")
    print("📁 Generated files:")
    print("  - knowledge_graph_network.png (static network)")
    print("  - knowledge_graph_interactive.html (interactive network)")
    print("  - knowledge_graph_analytics.html (analytics dashboard)")
    print("  - knowledge_graph_export.json (raw data)")

if __name__ == "__main__":
    main()

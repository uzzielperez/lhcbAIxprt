import streamlit as st
import pandas as pd
import numpy as np
from groq import Groq
import os
import tempfile
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
import pickle
import re
from collections import Counter
import base64
from PIL import Image
import io

# Document processing imports
import PyPDF2
from bs4 import BeautifulSoup
from pathlib import Path

# Vision API imports
try:
    from huggingface_vision_api import get_hf_processor
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

# OpenAI Vision (API-based)
try:
    from openai import OpenAI as OpenAIClient
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# Anthropic (Claude) Vision (API-based)
try:
    from anthropic import Anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

# Import ACE framework
from ace_framework import ACESystem, FeedbackEntry

# Import Optimized Agent (optional - falls back to original if not available)
OPTIMIZED_AGENT_AVAILABLE = False
STANDALONE_AGENT_AVAILABLE = False
try:
    import asyncio
    # nest_asyncio is optional - try to import but don't fail if missing
    try:
        import nest_asyncio
        nest_asyncio.apply()  # Allow nested event loops in Streamlit
    except ImportError:
        pass  # nest_asyncio not available, but we can still use asyncio.run()
    
    # Try full optimized agent first (requires accgpt_v2)
    try:
        import yaml  # PyYAML
        from optimized_hybrid_langgraph_agent import OptimizedHybridLangGraphAgent
        OPTIMIZED_AGENT_AVAILABLE = True
        print("✅ Full optimized agent available (with accgpt_v2)")
    except ImportError:
        # Try standalone optimized agent (no accgpt_v2 required!)
        try:
            from standalone_optimized_agent import StandaloneOptimizedAgent, create_standalone_agent
            STANDALONE_AGENT_AVAILABLE = True
            OPTIMIZED_AGENT_AVAILABLE = True  # Enable toggle for standalone too
            print("✅ Standalone optimized agent available (no accgpt_v2 required!)")
        except ImportError as e:
            missing_module = str(e).split("'")[1] if "'" in str(e) else "unknown"
            print(f"⚠️ Optimized agent not available. Missing: {missing_module}")
            print("   Using original RAG system.")
except Exception as e:
    print(f"⚠️ Error checking optimized agent: {e}")
    OPTIMIZED_AGENT_AVAILABLE = False
    STANDALONE_AGENT_AVAILABLE = False

# Set page config
st.set_page_config(
    page_title="Shifter Assistant",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS for ACE features
st.markdown("""
    <style>
    /* ---- Global dark canvas to match the mockups ---- */
    .stApp { background-color: #0a0d14; }
    .block-container {
        max-width: 880px !important;
        padding-top: 2.2rem !important;
    }

    /* ---- Centered bold title ---- */
    .app-title {
        font-size: 2.4rem;
        font-weight: 800;
        text-align: center;
        letter-spacing: -0.02em;
        margin: 0 0 1.6rem 0;
        color: #ffffff;
    }

    div[data-testid="stSidebar"] { background-color: #0e1117; }

    /* ---- Nav bar: rounded pill buttons, bright -> dim ---- */
    #nav-flow-anchor + div [data-testid="column"] button {
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        padding: 0.7rem 0.5rem !important;
        border: none !important;
        box-shadow: none !important;
        transition: transform 0.08s ease, filter 0.15s ease;
    }
    #nav-flow-anchor + div [data-testid="column"] button:hover {
        filter: brightness(1.08);
        transform: translateY(-1px);
    }
    #nav-flow-anchor + div [data-testid="column"]:nth-child(1) button {
        background: linear-gradient(135deg, #4ade80 0%, #16a34a 100%) !important;
        color: #052e16 !important;
    }
    #nav-flow-anchor + div [data-testid="column"]:nth-child(2) button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
        color: #ffffff !important;
    }
    #nav-flow-anchor + div [data-testid="column"]:nth-child(3) button {
        background: #4b5563 !important;
        color: #f9fafb !important;
    }
    #nav-flow-anchor + div [data-testid="column"]:nth-child(4) button {
        background: #1f2937 !important;
        color: #d1d5db !important;
        border: 1px solid #374151 !important;
    }
    #nav-flow-anchor + div button[kind="primary"] {
        outline: 2px solid rgba(255,255,255,0.85) !important;
        outline-offset: 2px !important;
    }

    /* ---- Rounded dark card for opened panels ---- */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #11151f;
        border: 1px solid #232a39 !important;
        border-radius: 16px !important;
        padding: 0.4rem 0.6rem !important;
    }

    /* ---- FAQ / link chips (secondary buttons inside cards) ---- */
    div[data-testid="stVerticalBlockBorderWrapper"] button[kind="secondary"] {
        background: #1a2030 !important;
        border: 1px solid #2b3447 !important;
        border-radius: 12px !important;
        color: #e5e7eb !important;
        font-weight: 500 !important;
        text-align: left !important;
        padding: 0.85rem 1rem !important;
        justify-content: flex-start !important;
        box-shadow: none !important;
        transition: border-color 0.15s ease, background 0.15s ease;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] button[kind="secondary"]:hover {
        background: #222a3d !important;
        border-color: #3b82f6 !important;
    }

    /* ---- Expanders styled as soft rows ---- */
    div[data-testid="stExpander"] details {
        background: #161b27 !important;
        border: 1px solid #262d3d !important;
        border-radius: 12px !important;
        margin-bottom: 0.5rem;
    }
    div[data-testid="stExpander"] summary {
        font-weight: 600 !important;
        font-size: 1.02rem !important;
        padding: 0.9rem 1.1rem !important;
    }

    /* ---- Chat bubble look ---- */
    div[data-testid="stChatMessage"] {
        background: #11151f;
        border: 1px solid #232a39;
        border-radius: 14px;
        padding: 0.6rem 0.9rem;
    }

    /* ---- Big rounded chat input with send icon ---- */
    div[data-testid="stChatInput"] textarea {
        min-height: 70px !important;
        font-size: 1.1rem !important;
        line-height: 1.5 !important;
        padding: 1.1rem 1.25rem !important;
    }
    div[data-testid="stChatInput"] > div {
        border-radius: 16px !important;
        border: 1px solid #2b3447 !important;
        background: #11151f !important;
    }
    div[data-testid="stChatInput"] { padding-bottom: 0.5rem; }
    .ace-metric {
        background-color: #f0f8ff;
        border: 2px solid #4CAF50;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }
    .feedback-container {
        background-color: #fff3e0;
        border: 2px solid #ff9800;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    .evolution-indicator {
        background-color: #e8f5e8;
        border-left: 5px solid #4CAF50;
        padding: 10px;
        margin: 5px 0;
    }
    .knowledge-graph-node {
        background-color: #f5f5f5;
        border: 1px solid #ddd;
        border-radius: 5px;
        padding: 10px;
        margin: 5px 0;
    }
    .adaptive-response {
        background-color: #f0f8ff;
        border: 2px solid #2196F3;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    .response-container {
        background-color: #ffffff;
        border: 2px solid #4CAF50;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        color: #000000;
    }
    .adaptive-response {
        background-color: #ffffff;
        border: 2px solid #2196F3;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        color: #000000;
    }
    .chat-message {
        padding: 10px;
        margin: 5px 0;
        border-radius: 10px;
    }
    .assistant-message {
        background-color: #f0f8f0;
        margin-right: 20px;
        color: #000000;
        border: 1px solid #ddd;
    }
    .image-container {
        border: 2px solid #2196F3;
        border-radius: 10px;
        padding: 10px;
        margin: 10px 0;
        background-color: #f8f9ff;
    }
    .vision-response {
        background-color: #fff3e0;
        border: 2px solid #ff9800;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        color: #000000;
    }
    </style>
    """, unsafe_allow_html=True)

# Vision capabilities
class ImageProcessor:
    """Handle image processing for vision LLM"""
    
    def __init__(self):
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp']
        self.max_image_size = 20 * 1024 * 1024  # 20MB max
    
    def validate_image(self, uploaded_file) -> bool:
        """Validate uploaded image"""
        try:
            file_extension = Path(uploaded_file.name).suffix.lower()
            if file_extension not in self.supported_formats:
                st.error(f"Unsupported image format: {file_extension}")
                return False
            
            if uploaded_file.size > self.max_image_size:
                st.error(f"Image too large. Max size: {self.max_image_size // (1024*1024)}MB")
                return False
            
            return True
        except Exception as e:
            st.error(f"Error validating image: {str(e)}")
            return False
    
    def process_image(self, uploaded_file) -> Optional[Dict[str, Any]]:
        """Process uploaded image for vision LLM"""
        try:
            if not self.validate_image(uploaded_file):
                return None
            
            # Read image
            image_bytes = uploaded_file.read()
            image = Image.open(io.BytesIO(image_bytes))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize if too large (keep aspect ratio)
            max_dimension = 1024
            if max(image.size) > max_dimension:
                ratio = max_dimension / max(image.size)
                new_size = tuple(int(dim * ratio) for dim in image.size)
                image = image.resize(new_size, Image.Resampling.LANCZOS)
            
            # Convert to base64
            buffer = io.BytesIO()
            image.save(buffer, format='JPEG', quality=85)
            image_base64 = base64.b64encode(buffer.getvalue()).decode()
            
            # Create image metadata
            image_data = {
                'filename': uploaded_file.name,
                'format': uploaded_file.type,
                'size': uploaded_file.size,
                'dimensions': image.size,
                'base64': image_base64,
                'upload_time': datetime.now().isoformat()
            }
            
            return image_data
            
        except Exception as e:
            st.error(f"Error processing image {uploaded_file.name}: {str(e)}")
            return None

# Import existing classes from the original system
class DocumentProcessor:
    """Handle document ingestion and processing"""
    
    def __init__(self):
        self.supported_formats = ['.pdf', '.txt', '.html', '.htm', '.md']
    
    def extract_text_from_pdf(self, file_content: bytes) -> str:
        """Extract text from PDF file"""
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(file_content))
            text = ""
            for page in reader.pages:
                text += page.extract_text()
            return text
        except Exception as e:
            st.error(f"Error processing PDF: {str(e)}")
            return ""
    
    def extract_text_from_html(self, file_content: bytes) -> str:
        """Extract text from HTML file with encoding detection"""
        try:
            encodings = ['utf-8', 'latin-1', 'windows-1252', 'iso-8859-1', 'cp1252']
            
            decoded_content = None
            for encoding in encodings:
                try:
                    decoded_content = file_content.decode(encoding)
                    break
                except (UnicodeDecodeError, LookupError):
                    continue
            
            if decoded_content is None:
                decoded_content = file_content.decode('utf-8', errors='replace')
            
            soup = BeautifulSoup(decoded_content, 'html.parser')
            for script in soup(["script", "style"]):
                script.decompose()
            text = soup.get_text()
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            return text
        except Exception as e:
            st.error(f"Error processing HTML: {str(e)}")
            return ""
    
    def process_document(self, uploaded_file) -> Dict[str, Any]:
        """Process uploaded document and return metadata + text"""
        try:
            file_extension = Path(uploaded_file.name).suffix.lower()
            
            if file_extension not in self.supported_formats:
                st.error(f"Unsupported file format: {file_extension}")
                return None
            
            if file_extension == '.pdf':
                text = self.extract_text_from_pdf(uploaded_file.read())
            elif file_extension in ['.html', '.htm']:
                text = self.extract_text_from_html(uploaded_file.read())
            else:
                file_bytes = uploaded_file.read()
                encodings = ['utf-8', 'latin-1', 'windows-1252', 'iso-8859-1', 'cp1252']
                
                text = None
                for encoding in encodings:
                    try:
                        text = file_bytes.decode(encoding)
                        break
                    except (UnicodeDecodeError, LookupError):
                        continue
                
                if text is None:
                    text = file_bytes.decode('utf-8', errors='replace')
            
            doc_data = {
                'filename': uploaded_file.name,
                'file_type': file_extension,
                'content': text,
                'upload_time': datetime.now().isoformat(),
                'size': len(text),
                'word_count': len(text.split())
            }
            
            return doc_data
            
        except Exception as e:
            st.error(f"Error processing document {uploaded_file.name}: {str(e)}")
            return None

class SimpleTextSearch:
    """Simple text-based search without machine learning dependencies"""
    
    def __init__(self):
        self.documents = []
        self.chunks = []
        self.chunk_metadata = []
    
    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk = ' '.join(chunk_words)
            chunks.append(chunk)
            
            if i + chunk_size >= len(words):
                break
        
        return chunks
    
    def add_document(self, doc_data: Dict[str, Any]):
        """Add document to search index"""
        try:
            chunks = self.chunk_text(doc_data['content'])
            
            self.documents.append(doc_data)
            doc_id = len(self.documents) - 1
            
            for i, chunk in enumerate(chunks):
                self.chunks.append(chunk)
                self.chunk_metadata.append({
                    'doc_id': doc_id,
                    'chunk_id': i,
                    'filename': doc_data['filename'],
                    'file_type': doc_data['file_type']
                })
            
            return True
            
        except Exception as e:
            st.error(f"Error adding document to search index: {str(e)}")
            return False
    
    def calculate_similarity(self, query: str, text: str) -> float:
        """Calculate simple text similarity using word overlap"""
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        text_words = set(re.findall(r'\b\w+\b', text.lower()))
        
        if not query_words or not text_words:
            return 0.0
        
        intersection = query_words.intersection(text_words)
        union = query_words.union(text_words)
        
        return len(intersection) / len(union) if union else 0.0
    
    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents using simple text matching"""
        try:
            if not self.chunks:
                return []
            
            results = []
            for i, chunk in enumerate(self.chunks):
                similarity = self.calculate_similarity(query, chunk)
                if similarity > 0:
                    metadata = self.chunk_metadata[i]
                    results.append({
                        'content': chunk,
                        'score': similarity,
                        'metadata': metadata,
                        'document': self.documents[metadata['doc_id']]
                    })
            
            results.sort(key=lambda x: x['score'], reverse=True)
            return results[:k]
            
        except Exception as e:
            st.error(f"Error searching: {str(e)}")
            return []
    
    def save_to_disk(self, path: str):
        """Save search index to disk"""
        try:
            data = {
                'documents': self.documents,
                'chunks': self.chunks,
                'chunk_metadata': self.chunk_metadata
            }
            
            with open(f"{path}.pkl", 'wb') as f:
                pickle.dump(data, f)
            
            return True
        except Exception as e:
            st.error(f"Error saving search index: {str(e)}")
            return False
    
    def load_from_disk(self, path: str):
        """Load search index from disk"""
        try:
            if os.path.exists(f"{path}.pkl"):
                with open(f"{path}.pkl", 'rb') as f:
                    data = pickle.load(f)
                
                self.documents = data.get('documents', [])
                self.chunks = data.get('chunks', [])
                self.chunk_metadata = data.get('chunk_metadata', [])
            
            return True
        except Exception as e:
            st.error(f"Error loading search index: {str(e)}")
            return False

class MemorySystem:
    """Handle conversation memory and context"""
    
    def __init__(self):
        self.conversation_history = []
        self.important_facts = []
        self.user_preferences = {}
        self.session_context = {}
    
    def add_conversation(self, user_query: str, assistant_response: str, context_docs: List[str] = None):
        """Add conversation to memory"""
        conversation = {
            'timestamp': datetime.now().isoformat(),
            'user_query': user_query,
            'assistant_response': assistant_response,
            'context_docs': context_docs or [],
            'session_id': st.session_state.get('session_id', 'default')
        }
        self.conversation_history.append(conversation)
        
        if len(self.conversation_history) > 50:
            self.conversation_history = self.conversation_history[-50:]
    
    def add_important_fact(self, fact: str, category: str = "general"):
        """Add important fact to memory"""
        fact_entry = {
            'fact': fact,
            'category': category,
            'timestamp': datetime.now().isoformat(),
            'relevance_count': 1
        }
        self.important_facts.append(fact_entry)
    
    def get_relevant_history(self, query: str, limit: int = 3) -> List[Dict]:
        """Get relevant conversation history based on current query"""
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        relevant_conversations = []
        
        for conv in reversed(self.conversation_history):
            conv_text = (conv['user_query'] + ' ' + conv['assistant_response']).lower()
            conv_words = set(re.findall(r'\b\w+\b', conv_text))
            overlap = len(query_words.intersection(conv_words))
            
            if overlap > 0:
                conv['relevance_score'] = overlap / len(query_words)
                relevant_conversations.append(conv)
        
        relevant_conversations.sort(key=lambda x: x['relevance_score'], reverse=True)
        return relevant_conversations[:limit]
    
    def get_context_prompt(self, query: str) -> str:
        """Generate context prompt from memory"""
        relevant_history = self.get_relevant_history(query)
        
        context_parts = []
        
        if relevant_history:
            context_parts.append("## Recent Relevant Conversations:")
            for conv in relevant_history:
                context_parts.append(f"Q: {conv['user_query']}")
                context_parts.append(f"A: {conv['assistant_response'][:200]}...")
                context_parts.append("---")
        
        if self.important_facts:
            context_parts.append("## Important Facts to Remember:")
            for fact in self.important_facts[-5:]:
                context_parts.append(f"- {fact['fact']} ({fact['category']})")
        
        return "\n".join(context_parts) if context_parts else ""

class ShifterRAGSystem:
    """Base RAG system for shifter assistance with vision capabilities"""
    
    def __init__(self):
        self.doc_processor = DocumentProcessor()
        self.search_engine = SimpleTextSearch()
        self.memory_system = MemorySystem()
        self.image_processor = ImageProcessor()
        self.groq_client = None
        self.openai_client = None
        self.anthropic_client = None
        self.optimized_agent = None
        
        # Initialize Groq client
        if "groq_api_key" in st.secrets:
            self.groq_client = Groq(api_key=st.secrets["groq_api_key"])
        
        # Initialize OpenAI client
        if OPENAI_AVAILABLE and "openai_api_key" in st.secrets:
            try:
                self.openai_client = OpenAIClient(api_key=st.secrets["openai_api_key"])
            except Exception:
                self.openai_client = None
        
        # Initialize Anthropic client
        if ANTHROPIC_AVAILABLE and "anthropic_api_key" in st.secrets:
            try:
                self.anthropic_client = Anthropic(api_key=st.secrets["anthropic_api_key"])
            except Exception:
                self.anthropic_client = None
        
        self.load_search_index()
        
        # Initialize Optimized Agent (cached)
        if OPTIMIZED_AGENT_AVAILABLE:
            self._init_optimized_agent()
    
    def load_search_index(self):
        """Load existing search index"""
        # Try to load from vision app first, then ACE-specific
        search_index_paths = ["shifter_docs_vision", "shifter_docs_ace", "shifter_docs_simple"]
        for path in search_index_paths:
            if os.path.exists(f"{path}.pkl"):
                self.search_engine.load_from_disk(path)
                break
    
    def save_search_index(self):
        """Save search index to disk"""
        search_index_path = "shifter_docs_ace"
        return self.search_engine.save_to_disk(search_index_path)
    
    @st.cache_resource
    def _init_optimized_agent(_self):
        """Initialize the optimized agent (cached across sessions).
        
        Tries full agent first (requires accgpt_v2), falls back to standalone.
        """
        if not OPTIMIZED_AGENT_AVAILABLE:
            return None
        
        # Try full optimized agent (requires accgpt_v2)
        if not STANDALONE_AGENT_AVAILABLE:
            try:
                import yaml
                
                # Load config (adjust path if needed)
                config_path = "./accgpt_v2/config.yaml"
                if not os.path.exists(config_path):
                    st.warning("⚠️ config.yaml not found. Optimized agent unavailable.")
                    return None
                
                with open(config_path) as f:
                    config = yaml.safe_load(f)
                
                # Initialize AccGPT
                from accgpt_v2.accgpt import ACCGPT
                accgpt = ACCGPT(config)
                
                # Create optimized agent
                agent = OptimizedHybridLangGraphAgent(
                    accgpt_instance=accgpt,
                    config_path=config_path,
                    enable_graphrag=True,  # Enable if you have GraphRAG
                    enable_mcp=False,  # Set True if you have MCP servers
                    mcp_servers=None,
                    enable_caching=True,  # Enable caching for speed!
                    enable_parallel_execution=True,  # Parallel tools!
                    verbose=False,
                )
                
                return agent
                
            except Exception as e:
                st.warning(f"⚠️ Full optimized agent failed: {e}")
                # Fall through to standalone
        
        # Try standalone optimized agent (no accgpt_v2 required!)
        if STANDALONE_AGENT_AVAILABLE:
            try:
                from standalone_optimized_agent import create_standalone_agent
                
                # Create standalone agent using existing search engine and Groq client
                agent = create_standalone_agent(
                    search_engine=_self.search_engine,
                    groq_client=_self.groq_client,
                    memory_system=_self.memory_system,
                )
                
                print("✅ Standalone optimized agent initialized (no accgpt_v2 required!)")
                return agent
                
            except Exception as e:
                st.error(f"❌ Failed to initialize standalone agent: {e}")
                return None
        
        return None
    
    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation (1 token ≈ 4 characters for English)."""
        return len(text) // 4
    
    def _truncate_context(self, context_docs: List[str], max_tokens: int = 2000) -> List[str]:
        """Truncate context documents to fit within token limit."""
        if not context_docs:
            return []
        
        # Start with empty list
        truncated_docs = []
        total_tokens = 0
        max_per_doc = max_tokens // len(context_docs) if context_docs else max_tokens
        
        for doc in context_docs:
            doc_tokens = self._estimate_tokens(doc)
            
            # If doc fits, add it
            if doc_tokens <= max_per_doc and total_tokens + doc_tokens <= max_tokens:
                truncated_docs.append(doc)
                total_tokens += doc_tokens
            # If doc is too large, truncate it
            elif doc_tokens > max_per_doc:
                # Truncate to max_per_doc tokens (roughly)
                max_chars = max_per_doc * 4
                truncated_doc = doc[:max_chars] + "... [truncated]"
                if total_tokens + max_per_doc <= max_tokens:
                    truncated_docs.append(truncated_doc)
                    total_tokens += max_per_doc
            # If we've hit the limit, stop
            if total_tokens >= max_tokens * 0.9:  # Leave 10% buffer
                break
        
        return truncated_docs
    
    def generate_response(self, query: str, context_docs: List[str] = None, use_memory: bool = True) -> str:
        """Generate response using Groq API with RAG context"""
        try:
            if not self.groq_client:
                return "Error: Groq API key not configured. Please add your Groq API key to Streamlit secrets."
            
            if not context_docs:
                search_results = self.search_engine.search(query, k=3)
                context_docs = [result['content'] for result in search_results]
            
            memory_context = ""
            if use_memory:
                memory_context = self.memory_system.get_context_prompt(query)
            
            system_prompt = """You are an expert shifter assistant designed to help operations personnel understand what to do when they encounter problems or have questions. 

Your role is to:
1. Provide clear, actionable guidance based on the available documentation
2. Break down complex procedures into step-by-step instructions
3. Highlight important safety considerations or critical points
4. Suggest who to contact or what resources to use when your knowledge isn't sufficient
5. Learn from previous conversations to provide better assistance

Always be concise but complete, and prioritize safety and accuracy."""

            # Truncate context to fit within token limits
            # Groq free tier: 6000 TPM, leave ~2000 for system prompt + query + response
            max_context_tokens = 3000  # Conservative limit
            truncated_docs = self._truncate_context(context_docs, max_context_tokens)
            
            # Truncate memory context if too long
            if memory_context and self._estimate_tokens(memory_context) > 500:
                memory_context = memory_context[:2000] + "... [truncated]"
            
            user_prompt = f"""Question: {query}

Available Documentation Context:
{chr(10).join(f'{i+1}. {doc[:500]}{"..." if len(doc) > 500 else ""}' for i, doc in enumerate(truncated_docs)) if truncated_docs else "No specific documentation found."}

{memory_context if memory_context else ""}

Please provide a helpful response based on the available information. If the documentation doesn't fully address the question, explain what you do know and suggest next steps."""

            # Estimate total tokens
            total_tokens = (
                self._estimate_tokens(system_prompt) +
                self._estimate_tokens(user_prompt) +
                1000  # For response
            )
            
            # Debug info (only in verbose mode)
            if st.session_state.get("debug_mode", False):
                st.sidebar.info(f"📊 Estimated tokens: {total_tokens}")
                st.sidebar.info(f"📄 Context docs: {len(truncated_docs)}/{len(context_docs)}")
            
            # Try with reduced context if first attempt fails
            max_retries = 2
            for attempt in range(max_retries):
                try:
                    response = self.groq_client.chat.completions.create(
                        model="llama-3.1-8b-instant",
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        temperature=0.3,
                        max_tokens=1000
                    )
                    
                    assistant_response = response.choices[0].message.content
                    
                    if use_memory:
                        doc_sources = [result['metadata']['filename'] for result in self.search_engine.search(query, k=3)]
                        self.memory_system.add_conversation(query, assistant_response, doc_sources)
                    
                    return assistant_response
                    
                except Exception as e:
                    error_str = str(e)
                    
                    # Check if it's a token limit error
                    if "413" in error_str or "too large" in error_str.lower() or "tokens per minute" in error_str.lower():
                        if attempt < max_retries - 1:
                            # Reduce context size by 50% and retry
                            max_context_tokens = int(max_context_tokens * 0.5)
                            truncated_docs = self._truncate_context(context_docs, max_context_tokens)
                            user_prompt = f"""Question: {query}

Available Documentation Context:
{chr(10).join(f'{i+1}. {doc[:300]}{"..." if len(doc) > 300 else ""}' for i, doc in enumerate(truncated_docs)) if truncated_docs else "No specific documentation found."}

Please provide a helpful response based on the available information."""
                            st.warning(f"⚠️ Request too large, retrying with reduced context (attempt {attempt + 1}/{max_retries})...")
                            continue
                        else:
                            # Final attempt failed - return helpful error
                            return f"""❌ **Request Too Large Error**

Your query retrieved too much context ({len(context_docs)} documents), exceeding Groq's free tier limit (6000 tokens/minute).

**Solutions:**
1. **Reduce context**: The system has automatically reduced context size. Try your query again.
2. **Upgrade Groq**: Upgrade to Dev Tier at https://console.groq.com/settings/billing
3. **Shorter query**: Try a more specific question that retrieves fewer documents
4. **Wait**: The rate limit resets every minute - try again in a moment

**Debug Info:**
- Documents retrieved: {len(context_docs)}
- Documents used: {len(truncated_docs)}
- Estimated tokens: ~{total_tokens}

**Error details:** {error_str}"""
                    else:
                        # Other error - return as-is
                        return f"Error generating response: {error_str}"
            
            return "Error: Could not generate response after retries."
            
        except Exception as e:
            error_str = str(e)
            if "413" in error_str or "too large" in error_str.lower():
                return f"""❌ **Request Too Large**

Your query is too large for Groq's free tier (6000 tokens/minute limit).

**Quick fixes:**
1. Try a shorter, more specific question
2. Wait 1 minute for rate limit reset
3. Upgrade to Groq Dev Tier for higher limits

**Error:** {error_str}"""
            return f"Error generating response: {error_str}"
    
    def generate_response_optimized(self, query: str, progress_placeholder=None) -> Dict[str, Any]:
        """Generate response using optimized agent (full or standalone).
        
        Returns dict with response, urls, confidence scores, and performance metrics.
        """
        if not self.optimized_agent:
            return {
                "response": "❌ Optimized agent not available. Please check configuration.",
                "urls": [],
                "confidence": [],
                "performance": {"latency_seconds": 0}
            }
        
        try:
            # Check if it's standalone agent (different interface)
            # Standalone agent has 'search_engine' attribute, full agent doesn't
            is_standalone = hasattr(self.optimized_agent, 'search_engine')
            
            if STANDALONE_AGENT_AVAILABLE and is_standalone:
                # Standalone agent (no accgpt_v2 required)
                def stream_callback(event: Dict[str, Any]):
                    if progress_placeholder and event.get("message"):
                        progress_placeholder.info(event["message"])
                
                # Run standalone agent (async)
                result = asyncio.run(self.optimized_agent.predict(
                    query=query,
                    stream_callback=stream_callback if progress_placeholder else None,
                    use_memory=True,
                    k=5  # Number of documents to retrieve
                ))
                
                return result
            else:
                # Full optimized agent (requires accgpt_v2)
                from accgpt_v2.user import User
                import yaml
                
                # Load config
                with open("./accgpt_v2/config.yaml") as f:
                    config = yaml.safe_load(f)
                
                # Create user object
                user = User(config, user_id=0)
                
                # Create streaming callback for progress updates
                def stream_callback(event: Dict[str, Any]):
                    if progress_placeholder and event.get("message"):
                        progress_placeholder.info(event["message"])
                
                # Run optimized agent
                result = asyncio.run(self.optimized_agent.predict(
                    query=query,
                    user=user,
                    stream_callback=stream_callback if progress_placeholder else None
                ))
                
                return result
            
        except Exception as e:
            st.error(f"Error with optimized agent: {e}")
            return {
                "response": f"Error: {str(e)}",
                "urls": [],
                "confidence": [],
                "performance": {"latency_seconds": 0}
            }
    
    def generate_vision_response(self, query: str, image_data: Dict, context_docs: List[str] = None, use_memory: bool = True) -> str:
        """Generate response using vision-capable model (OpenAI, Anthropic, or HuggingFace)"""
        try:
            # Try OpenAI first if available
            if self.openai_client:
                return self._generate_openai_vision_response(query, image_data, context_docs, use_memory)
            elif self.anthropic_client:
                return self._generate_anthropic_vision_response(query, image_data, context_docs, use_memory)
            elif HF_AVAILABLE:
                return self._generate_huggingface_vision_response(query, image_data, context_docs, use_memory)
            else:
                return """⚠️ **No Vision Models Available**
                
No vision models are currently available. Please:

1. **Configure OpenAI API key** in Streamlit secrets: `openai_api_key = "your_key_here"`
2. **Or configure Anthropic API key**: `anthropic_api_key = "your_key_here"`
3. **Or install HuggingFace dependencies**: `pip install transformers torch`

**Available APIs:**
- OpenAI GPT-4o (Vision)
- Anthropic Claude (Vision)
- HuggingFace (Vision)"""
            
        except Exception as e:
            return f"Error generating vision response: {str(e)}"
    
    def _generate_openai_vision_response(self, query: str, image_data: Dict, context_docs: List[str] = None, use_memory: bool = True) -> str:
        """Generate response using OpenAI Vision models"""
        try:
            if not self.openai_client:
                return "❌ OpenAI API key not configured. Add `openai_api_key` to Streamlit secrets."

            # Get relevant documents
            if not context_docs:
                search_results = self.search_engine.search(query, k=3)
                context_docs = [result['content'] for result in search_results]

            # Get memory context
            memory_context = ""
            if use_memory:
                memory_context = self.memory_system.get_context_prompt(query)

            system_prompt = """You are an expert shifter assistant with vision capabilities. Analyze images and provide:
1) Clear description of what you see
2) Actionable next steps and safety notes
3) Relevant troubleshooting suggestions if applicable"""

            user_text = f"""Question: {query}

Available Documentation Context:
{chr(10).join(context_docs) if context_docs else "No specific documentation found."}

{memory_context}

Please be concise and actionable."""

            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_data['base64']}"}
                        }
                    ]
                }
            ]

            resp = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.3,
                max_tokens=1200
            )

            assistant_response = resp.choices[0].message.content

            # Add to memory
            if use_memory:
                doc_sources = [result['metadata']['filename'] for result in self.search_engine.search(query, k=3)]
                self.memory_system.add_conversation(query, assistant_response, doc_sources, image_data)

            return assistant_response
        except Exception as e:
            return f"❌ Error with OpenAI Vision API: {str(e)}"

    def _generate_anthropic_vision_response(self, query: str, image_data: Dict, context_docs: List[str] = None, use_memory: bool = True) -> str:
        """Generate response using Anthropic Claude vision models"""
        try:
            if not self.anthropic_client:
                return "❌ Anthropic API key not configured. Add `anthropic_api_key` to Streamlit secrets."

            if not context_docs:
                search_results = self.search_engine.search(query, k=3)
                context_docs = [result['content'] for result in search_results]

            memory_context = ""
            if use_memory:
                memory_context = self.memory_system.get_context_prompt(query)

            user_text = f"""Question: {query}\n\nAvailable Documentation Context:\n{chr(10).join(context_docs) if context_docs else "No specific documentation found."}\n\n{memory_context}\n\nPlease be concise and actionable."""

            content = [
                {"type": "text", "text": user_text},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_data['base64']
                    }
                }
            ]

            resp = self.anthropic_client.messages.create(
                model="claude-3-5-sonnet-latest",
                max_tokens=1200,
                temperature=0.3,
                messages=[{"role": "user", "content": content}]
            )

            # Claude returns a list of content blocks
            assistant_response = "".join(
                block.text for block in getattr(resp, 'content', []) if getattr(block, 'type', '') == 'text'
            ) or str(resp)

            if use_memory:
                doc_sources = [result['metadata']['filename'] for result in self.search_engine.search(query, k=3)]
                self.memory_system.add_conversation(query, assistant_response, doc_sources, image_data)

            return assistant_response
        except Exception as e:
            return f"❌ Error with Anthropic Vision API: {str(e)}"

    def _generate_huggingface_vision_response(self, query: str, image_data: Dict, context_docs: List[str] = None, use_memory: bool = True) -> str:
        """Generate response using HuggingFace vision models"""
        try:
            if not HF_AVAILABLE:
                return "❌ HuggingFace API not available. Check your internet connection."
            
            # Get HuggingFace processor
            hf_processor = get_hf_processor()
            
            # Get relevant documents
            if not context_docs:
                search_results = self.search_engine.search(query, k=3)
                context_docs = [result['content'] for result in search_results]

            # Get memory context
            memory_context = ""
            if use_memory:
                memory_context = self.memory_system.get_context_prompt(query)

            # Enhance query with context for better API results
            enhanced_query = f"""As a shifter assistant, analyze this image and provide helpful guidance.

Question: {query}

Available Documentation Context:
{chr(10).join(context_docs) if context_docs else "No specific documentation found."}

{memory_context}

Please analyze the image and provide clear, actionable guidance based on both the visual information and available documentation. Focus on safety, procedures, and troubleshooting if relevant."""
            
            # Analyze with HuggingFace API
            response = hf_processor.analyze_image(image_data, enhanced_query, "llava-1.5-7b-hf")
            
            # Add to memory
            if use_memory:
                doc_sources = [result['metadata']['filename'] for result in self.search_engine.search(query, k=3)]
                self.memory_system.add_conversation(query, response, doc_sources, image_data)
            
            return response
            
        except Exception as e:
            return f"❌ Error with HuggingFace API: {str(e)}"

# Initialize session state
if 'ace_rag_system' not in st.session_state:
    base_rag = ShifterRAGSystem()
    st.session_state.ace_rag_system = ACESystem(base_rag)

if 'session_id' not in st.session_state:
    st.session_state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

# Load ACE state if available
st.session_state.ace_rag_system.load_ace_state("shifter_docs_ace")


IMPORTANT_TWIKI_PAGES = [
    {
        "title": "PLUME Piquet Checklist",
        "url": "https://codimd.web.cern.ch/OD6xgufYTtyt8opMdSlYIA?view#",
        "description": "Morning checklist and piquet duties for PLUME.",
    },
    {
        "title": "CALO Piquet Instructions",
        "url": "https://lbtwiki.cern.ch/bin/view/CALO/CaloPiquetInstructions",
        "description": "Calorimeter piquet instructions and procedures.",
    },
    {
        "title": "CALO Piquet FAQ",
        "url": "https://lbtwiki.cern.ch/bin/view/CALO/CaloPiquetFAQ",
        "description": "Frequently asked questions for CALO piquet.",
    },
]

FAQ_ITEMS = [
    {"icon": "📋", "label": "Morning checklist", "question": "What is the PLUME piquet morning checklist?"},
    {"icon": "👤", "label": "Experts on call", "question": "Who are the CALO and PLUME experts on call?"},
    {"icon": "🔄", "label": "Restart ECAL/HCAL", "question": "How do I restart the ECAL or HCAL system?"},
    {"icon": "⏻", "label": "CALO shutdown", "question": "What are the emergency shutdown procedures for CALO?"},
    {"icon": "⚠️", "label": "4-cells problem", "question": "How do I solve the 4 vertical cells problem?"},
    {"icon": "🔔", "label": "PLUME alarms", "question": "How do I handle PLUME alarms?"},
]

GET_STARTED_STEPS = [
    {
        "title": "Request an online account",
        "summary": "Email Lbonline.Support@cern.ch for online access.",
        "body": (
            "Email **Lbonline.Support@cern.ch** and explain that you need an online account "
            "because you will do a **piquet for PLUME and CALO**. Mention that you need the "
            "permissions necessary for these two sub-detectors (SDs)."
        ),
    },
    {
        "title": "Request a dosimeter",
        "summary": "Fill the dosimeter request form, pick up before the run meeting.",
        "body": (
            "Fill out the [dosimeter request form](https://cern.service-now.com/service-portal?"
            "id=sc_cat_item&name=dosimeter-request-mpa-ext&se=dosimeter-distribution) and "
            "indicate the day you need to pick it up — usually **Monday or Tuesday morning**, "
            "before the run meeting."
        ),
    },
]

MORNING_CHECKLIST_LINKS = [
    {
        "system": "PLUME",
        "title": "PLUME Piquet Checklist",
        "url": "https://codimd.web.cern.ch/OD6xgufYTtyt8opMdSlYIA?view#",
    },
    {
        "system": "CALO",
        "title": "Calorimeter Piquet Instructions",
        "url": "https://lbtwiki.cern.ch/bin/view/CALO/CaloPiquetInstructions",
    },
    {
        "system": "CALO",
        "title": "Calorimeter Piquet FAQ",
        "url": "https://lbtwiki.cern.ch/bin/view/CALO/CaloPiquetFAQ",
    },
]


def _get_assistant_response(user_query: str, use_memory: bool = True) -> str:
    """Generate a chat response using the configured RAG backend."""
    use_optimized = st.session_state.get("use_optimized_agent", False)
    if use_optimized:
        result = st.session_state.ace_rag_system.generate_response_optimized(user_query)
        return result["response"]
    response, _ = st.session_state.ace_rag_system.process_query_with_ace(
        user_query, use_memory=use_memory
    )
    return response


def _queue_chat_query(query: str) -> None:
    st.session_state.pending_query = query.strip()
    st.session_state.active_panel = None


def _process_chat_query(user_query: str) -> None:
    if not user_query.strip():
        return

    st.session_state.messages.append({"role": "user", "content": user_query.strip()})
    with st.spinner("Thinking..."):
        response = _get_assistant_response(user_query.strip())
    st.session_state.messages.append({"role": "assistant", "content": response})


def _render_info_panel(panel_key: str) -> None:
    if panel_key == "faq":
        st.markdown(
            "<div style='text-align:center; font-size:2rem; margin:0.5rem 0 0.2rem;'>💬</div>"
            "<p style='text-align:center; color:#9ca3af; margin:0 0 1rem;'>Tap a topic to ask.</p>",
            unsafe_allow_html=True,
        )
        cols = st.columns(2)
        for i, item in enumerate(FAQ_ITEMS):
            with cols[i % 2]:
                if st.button(
                    f"{item['icon']}\u2002{item['label']}",
                    key=f"faq_btn_{i}",
                    use_container_width=True,
                ):
                    _queue_chat_query(item["question"])
                    st.rerun()

    elif panel_key == "twiki":
        for page in IMPORTANT_TWIKI_PAGES:
            st.markdown(f"- [{page['title']}]({page['url']})")

    elif panel_key == "get_started":
        for i, step in enumerate(GET_STARTED_STEPS, start=1):
            with st.expander(f"{i}. {step['title']}  ·  {step['summary']}", expanded=False):
                st.markdown(step["body"])

    elif panel_key == "checklist":
        for i, item in enumerate(MORNING_CHECKLIST_LINKS):
            col_link, col_btn = st.columns([3, 1])
            with col_link:
                st.markdown(f"**{item['system']}** · [{item['title']}]({item['url']})")
            with col_btn:
                if st.button("Ask", key=f"checklist_ask_{i}", use_container_width=True):
                    _queue_chat_query(f"Walk me through the {item['title']}")
                    st.rerun()


def _render_advanced_sidebar() -> None:
    with st.sidebar:
        st.markdown("### Settings")

        with st.expander("Documents", expanded=False):
            uploaded_files = st.file_uploader(
                "Upload documentation",
                type=["pdf", "txt", "html", "htm", "md"],
                accept_multiple_files=True,
                label_visibility="collapsed",
            )
            if uploaded_files and st.button("Process documents", use_container_width=True):
                with st.spinner("Processing..."):
                    success_count = 0
                    for uploaded_file in uploaded_files:
                        doc_data = st.session_state.ace_rag_system.adaptive_pipeline.base_rag.doc_processor.process_document(uploaded_file)
                        if doc_data and st.session_state.ace_rag_system.adaptive_pipeline.base_rag.search_engine.add_document(doc_data):
                            success_count += 1
                    if success_count > 0:
                        st.session_state.ace_rag_system.adaptive_pipeline.base_rag.save_search_index()
                        st.success(f"Processed {success_count} document(s).")

            total_docs = len(st.session_state.ace_rag_system.adaptive_pipeline.base_rag.search_engine.documents)
            total_chunks = len(st.session_state.ace_rag_system.adaptive_pipeline.base_rag.search_engine.chunks)
            st.caption(f"{total_docs} documents · {total_chunks} chunks indexed")

        with st.expander("Vision analysis", expanded=False):
            uploaded_image = st.file_uploader(
                "Upload an image",
                type=["jpg", "jpeg", "png", "gif", "bmp", "webp"],
                key="sidebar_vision_image",
            )
            vision_query = st.text_input(
                "Question about the image",
                placeholder="What should I check on this screen?",
            )
            if uploaded_image and st.button("Analyze image", use_container_width=True):
                image_data = st.session_state.ace_rag_system.adaptive_pipeline.base_rag.image_processor.process_image(uploaded_image)
                if image_data:
                    query = vision_query.strip() or "Describe what you see and suggest next steps."
                    with st.spinner("Analyzing image..."):
                        vision_response = st.session_state.ace_rag_system.adaptive_pipeline.base_rag.generate_vision_response(
                            query, image_data, use_memory=True
                        )
                    st.session_state.messages.append({"role": "user", "content": f"🖼️ {query}"})
                    st.session_state.messages.append({"role": "assistant", "content": vision_response})
                    st.rerun()

        with st.expander("Advanced", expanded=False):
            st.session_state.debug_mode = st.toggle("Debug mode", value=st.session_state.get("debug_mode", False))
            if OPTIMIZED_AGENT_AVAILABLE:
                st.session_state.use_optimized_agent = st.toggle(
                    "Use optimized agent",
                    value=st.session_state.get("use_optimized_agent", False),
                )
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()


def main():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_panel" not in st.session_state:
        st.session_state.active_panel = None
    if "use_optimized_agent" not in st.session_state:
        st.session_state.use_optimized_agent = False

    _render_advanced_sidebar()

    st.markdown('<p class="app-title">Shifter Assistant</p>', unsafe_allow_html=True)

    st.markdown('<div id="nav-flow-anchor"></div>', unsafe_allow_html=True)
    nav_cols = st.columns(4)
    panel_options = [
        ("get_started", "💬\u2002Start"),
        ("checklist", "📋\u2002Checklist"),
        ("faq", "❓\u2002FAQ"),
        ("twiki", "📖\u2002Wiki"),
    ]
    for col, (panel_key, label) in zip(nav_cols, panel_options):
        with col:
            is_active = st.session_state.active_panel == panel_key
            if st.button(
                label,
                key=f"nav_{panel_key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.active_panel = None if is_active else panel_key
                st.rerun()

    if st.session_state.active_panel:
        with st.container(border=True):
            _render_info_panel(st.session_state.active_panel)

    if st.session_state.get("pending_query"):
        _process_chat_query(st.session_state.pending_query)
        st.session_state.pending_query = None

    if not st.session_state.messages:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown("Ask me about **PLUME** or **CALO** — or tap a button above.")

    for message in st.session_state.messages:
        avatar = "🤖" if message["role"] == "assistant" else None
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])

    if user_query := st.chat_input("What do you need help with?"):
        _process_chat_query(user_query)
        st.rerun()


if __name__ == "__main__":
    main()

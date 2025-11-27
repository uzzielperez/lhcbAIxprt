"""
Shifter Assistant RAG System with ChatGPT-like Interface
Modern, clean chat interface similar to ChatGPT/OpenUI
"""

import streamlit as st
import streamlit.components.v1 as components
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

# Import ACE framework
from ace_framework import ACESystem, FeedbackEntry

# Set page config - minimal, clean design
st.set_page_config(
    page_title="RAG Assistant", 
    page_icon="💬", 
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items=None
)

# Modern ChatGPT-like CSS
st.markdown("""
    <style>
    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main container styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 900px;
    }
    
    /* Chat message styling */
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: flex-start;
    }
    
    .chat-message.user {
        background-color: #f0f0f0;
        margin-left: 20%;
        flex-direction: row-reverse;
    }
    
    .chat-message.assistant {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        margin-right: 20%;
    }
    
    .chat-message .avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        margin: 0 0.75rem;
        flex-shrink: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        font-size: 14px;
    }
    
    .chat-message.user .avatar {
        background-color: #19c37d;
        color: white;
    }
    
    .chat-message.assistant .avatar {
        background-color: #ab68ff;
        color: white;
    }
    
    .chat-message .message-content {
        flex: 1;
        line-height: 1.6;
    }
    
    /* Input area styling */
    .stChatInput {
        position: fixed;
        bottom: 0;
        left: 0;
        right: 0;
        background: white;
        border-top: 1px solid #e0e0e0;
        padding: 1rem;
        z-index: 100;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        padding-top: 1rem;
    }
    
    /* Code blocks */
    .chat-message pre {
        background-color: #f5f5f5;
        border-radius: 0.25rem;
        padding: 0.75rem;
        overflow-x: auto;
        margin: 0.5rem 0;
    }
    
    /* Links */
    .chat-message a {
        color: #19c37d;
        text-decoration: none;
    }
    
    .chat-message a:hover {
        text-decoration: underline;
    }
    
    /* Loading indicator */
    .thinking {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        color: #666;
        font-style: italic;
        padding: 0.5rem;
    }
    
    .thinking::before {
        content: "🤔";
        animation: pulse 1.5s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    /* Source citations */
    .sources {
        margin-top: 0.5rem;
        padding-top: 0.5rem;
        border-top: 1px solid #e0e0e0;
        font-size: 0.85rem;
        color: #666;
    }
    
    .sources-title {
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    
    /* Feedback buttons */
    .feedback-buttons {
        display: flex;
        gap: 0.5rem;
        margin-top: 0.5rem;
        padding-top: 0.5rem;
        border-top: 1px solid #e0e0e0;
    }
    
    /* Responsive */
    @media (max-width: 768px) {
        .chat-message.user {
            margin-left: 0;
        }
        .chat-message.assistant {
            margin-right: 0;
        }
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_system" not in st.session_state:
    # Initialize your RAG system here
    # This is a placeholder - you'll need to import your actual RAG system
    st.session_state.rag_system = None
    st.warning("⚠️ RAG system not initialized. Please configure your system.")

# Sidebar for settings
with st.sidebar:
    st.title("⚙️ Settings")
    
    # Model selection
    model_option = st.selectbox(
        "Model",
        ["GPT-4", "Claude", "Llama"],
        help="Select the language model to use"
    )
    
    # Memory toggle
    use_memory = st.checkbox(
        "Use conversation memory",
        value=True,
        help="Remember previous messages in the conversation"
    )
    
    # Clear chat button
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    
    # Document upload
    st.subheader("📄 Documents")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=['pdf', 'txt', 'html', 'md'],
        accept_multiple_files=True,
        help="Upload documents to add to the knowledge base"
    )
    
    if uploaded_files:
        if st.button("Process Documents", use_container_width=True):
            with st.spinner("Processing documents..."):
                # Process documents here
                st.success(f"✅ Processed {len(uploaded_files)} documents")
    
    st.divider()
    
    # System info
    st.subheader("ℹ️ System Info")
    st.caption(f"Messages: {len(st.session_state.messages)}")
    if st.session_state.rag_system:
        st.caption("✅ RAG System: Active")
    else:
        st.caption("⚠️ RAG System: Not configured")

# Main chat interface
st.title("💬 RAG Assistant")
st.caption("Ask me anything about your documents")

# Display chat history
chat_container = st.container()
with chat_container:
    for message in st.session_state.messages:
        role = message["role"]
        content = message["content"]
        
        with st.chat_message(role):
            st.markdown(content)
            
            # Show sources if available
            if "sources" in message and message["sources"]:
                with st.expander("📚 Sources"):
                    for source in message["sources"]:
                        st.caption(f"• {source}")

# Chat input at the bottom
if prompt := st.chat_input("Type your message here..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Here you would call your RAG system
            # For now, using a placeholder
            if st.session_state.rag_system:
                # response = st.session_state.rag_system.generate_response(prompt, use_memory=use_memory)
                response = f"Response to: {prompt}\n\n(This is a placeholder. Connect your RAG system to generate actual responses.)"
            else:
                response = "⚠️ RAG system not configured. Please set up your RAG system first."
            
            # Display response
            st.markdown(response)
            
            # Placeholder for sources
            sources = []  # Get sources from your RAG system
            if sources:
                with st.expander("📚 Sources"):
                    for source in sources:
                        st.caption(f"• {source}")
    
    # Add assistant response to chat history
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "sources": sources
    })
    
    # Rerun to update the chat
    st.rerun()

# Footer with feedback
st.markdown("---")
col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    feedback = st.radio(
        "Was this helpful?",
        ["👍", "👎"],
        horizontal=True,
        label_visibility="collapsed"
    )


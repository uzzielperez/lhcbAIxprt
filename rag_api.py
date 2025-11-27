#!/usr/bin/env python3
"""
FastAPI wrapper for the RAG system.

This API exposes the RAG functionality so it can be called from Cursor or other tools.
"""

import os
import sys
import base64
from typing import Optional, List, Dict, Any
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

# Add the current directory to path to import RAG modules
sys.path.insert(0, str(Path(__file__).parent))

# Import RAG components
from shifter_rag_app_ace_vision import VisionRAGSystem, DocumentProcessor
from ace_framework import ACESystem
from sequential_rag_agent import SequentialRAGAgent
from groq import Groq

# Initialize FastAPI app
app = FastAPI(
    title="RAG API",
    description="API for the RAG system with ACE framework and Sequential RAG Agent",
    version="1.0.0"
)

# Enable CORS for Cursor and other tools
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global RAG system instance
rag_system: Optional[VisionRAGSystem] = None
ace_system: Optional[ACESystem] = None
sequential_agent: Optional[SequentialRAGAgent] = None


# Pydantic models for request/response
class QueryRequest(BaseModel):
    """Request model for text queries."""
    query: str = Field(..., description="The query to process")
    model: Optional[str] = Field(default="llama-3.1-8b-instant", description="Model to use")
    use_memory: bool = Field(default=True, description="Whether to use conversation memory")
    enable_react: bool = Field(default=False, description="Enable Sequential RAG Agent")
    enable_refinement: bool = Field(default=False, description="Enable response refinement")


class VisionQueryRequest(BaseModel):
    """Request model for vision queries."""
    query: str = Field(..., description="The query about the image")
    image_base64: str = Field(..., description="Base64-encoded image")
    image_filename: Optional[str] = Field(default="image.jpg", description="Image filename")
    model: Optional[str] = Field(default=None, description="Vision model to use")
    use_memory: bool = Field(default=True, description="Whether to use conversation memory")
    enable_refinement: bool = Field(default=False, description="Enable response refinement")


class DocumentUploadResponse(BaseModel):
    """Response model for document upload."""
    success: bool
    filename: str
    message: str
    document_count: int


class QueryResponse(BaseModel):
    """Response model for queries."""
    response: str
    sources: List[str]
    ace_metrics: Dict[str, Any]
    execution_time: float
    model_used: str


class KnowledgeGraphResponse(BaseModel):
    """Response model for knowledge graph info."""
    total_nodes: int
    categories: List[str]
    top_nodes: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    rag_initialized: bool
    ace_initialized: bool
    documents_loaded: int
    knowledge_graph_nodes: int


def initialize_rag_system():
    """Initialize the RAG system with API keys from environment variables."""
    global rag_system, ace_system
    
    # Mock streamlit secrets and session_state for API initialization
    import streamlit as st
    
    class MockSecrets:
        def __init__(self):
            self.secrets = {
                "groq_api_key": os.getenv("GROQ_API_KEY", ""),
                "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
                "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY", ""),
                "huggingface_api_key": os.getenv("HUGGINGFACE_API_KEY", ""),
            }
        
        def __getitem__(self, key):
            return self.secrets.get(key)
        
        def __contains__(self, key):
            return key in self.secrets
    
    class MockSessionState:
        def __init__(self):
            self.data = {}
        def get(self, key, default=None):
            return self.data.get(key, default)
        def __setitem__(self, key, value):
            self.data[key] = value
        def __getitem__(self, key):
            return self.data.get(key)
    
    # Temporarily replace st.secrets and session_state
    original_secrets = getattr(st, 'secrets', None)
    original_session_state = getattr(st, 'session_state', None)
    
    st.secrets = MockSecrets()
    st.session_state = MockSessionState()
    st.session_state["clear_documents"] = False
    
    try:
        # Initialize RAG system
        rag_system = VisionRAGSystem()
        
        # Initialize ACE system
        ace_system = ACESystem(rag_system)
        rag_system.ace_system = ace_system
        rag_system.adaptive_pipeline = ace_system.adaptive_pipeline
        rag_system.context_engine = ace_system.context_engine
        
        print("✅ RAG system initialized successfully")
        print(f"   Documents loaded: {len(rag_system.search_engine.documents)}")
        print(f"   Knowledge graph nodes: {len(rag_system.context_engine.knowledge_graph)}")
        
    except Exception as e:
        import traceback
        print(f"❌ Error initializing RAG system: {traceback.format_exc()}")
        raise
    finally:
        # Restore original secrets and session_state
        if original_secrets:
            st.secrets = original_secrets
        if original_session_state:
            st.session_state = original_session_state


@app.on_event("startup")
async def startup_event():
    """Initialize RAG system on startup."""
    print("🚀 Starting RAG API server...")
    initialize_rag_system()


@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    if not rag_system:
        return HealthResponse(
            status="error",
            rag_initialized=False,
            ace_initialized=False,
            documents_loaded=0,
            knowledge_graph_nodes=0
        )
    
    return HealthResponse(
        status="healthy",
        rag_initialized=rag_system is not None,
        ace_initialized=ace_system is not None,
        documents_loaded=len(rag_system.search_engine.documents),
        knowledge_graph_nodes=len(rag_system.context_engine.knowledge_graph)
    )


@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """Process a text query using the RAG system."""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    if not rag_system.groq_client:
        raise HTTPException(status_code=503, detail="Groq API key not configured")
    
    start_time = datetime.now()
    
    try:
        # Set model (using direct assignment since we're in API context)
        # The ACE system will use the model from the request
        pass  # Model is passed directly to ACE methods
        
        # Initialize sequential agent if needed
        global sequential_agent
        if request.enable_react:
            if not sequential_agent:
                sequential_agent = SequentialRAGAgent(
                    search_engine=rag_system.search_engine,
                    groq_client=rag_system.groq_client,
                    model=request.model,
                    max_calls=5
                )
            else:
                sequential_agent.model = request.model
                sequential_agent.reset()
            
            # Run sequential agent
            sequential_result = sequential_agent.run(request.query)
            
            # Extract analysis and enhance query
            if "=== RAG Agent's Analysis ===" in sequential_result:
                parts = sequential_result.split("=== RAG Agent's Analysis ===")
                if len(parts) > 1:
                    analysis_part = parts[1].split("=== Raw Contexts Retrieved ===")[0].strip()
                    enhanced_query = f"{request.query}\n\n[Sequential search analysis: {analysis_part[:500]}]"
                else:
                    enhanced_query = request.query
            else:
                enhanced_query = request.query
        else:
            enhanced_query = request.query
        
        # Process query with ACE
        if request.enable_refinement:
            # Generate initial response
            initial_response, ace_metrics = ace_system.process_query_with_ace(
                enhanced_query, use_memory=request.use_memory
            )
            
            # Refine response
            refined_response = ace_system.refine_response_with_ace(
                enhanced_query, initial_response, ace_metrics
            )
            response_text = refined_response
        else:
            response_text, ace_metrics = ace_system.process_query_with_ace(
                enhanced_query, use_memory=request.use_memory
            )
        
        # Get sources
        search_results = rag_system.search_engine.search(enhanced_query, k=3)
        sources = [result['metadata']['filename'] for result in search_results] if search_results else []
        
        execution_time = (datetime.now() - start_time).total_seconds()
        
        return QueryResponse(
            response=response_text,
            sources=sources,
            ace_metrics=ace_metrics,
            execution_time=execution_time,
            model_used=request.model
        )
    
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"❌ Error processing query: {error_details}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.post("/vision", response_model=QueryResponse)
async def process_vision_query(request: VisionQueryRequest):
    """Process a vision query (image + text) using the RAG system."""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    start_time = datetime.now()
    
    try:
        # Decode image
        image_bytes = base64.b64decode(request.image_base64)
        
        # Process image
        image_data = rag_system.image_processor.process_image(
            image_bytes, request.image_filename
        )
        
        # Model is handled by the vision processing method
        pass
        
        # Process vision query with ACE
        if request.enable_refinement:
            initial_response, ace_metrics = ace_system.process_vision_query_with_ace(
                request.query, image_data, use_memory=request.use_memory
            )
            refined_response = ace_system.refine_response_with_ace(
                request.query, initial_response, ace_metrics, image_data=image_data
            )
            response_text = refined_response
        else:
            response_text, ace_metrics = ace_system.process_vision_query_with_ace(
                request.query, image_data, use_memory=request.use_memory
            )
        
        # Get sources
        search_results = rag_system.search_engine.search(request.query, k=3)
        sources = [result['metadata']['filename'] for result in search_results] if search_results else []
        
        execution_time = (datetime.now() - start_time).total_seconds()
        
        return QueryResponse(
            response=response_text,
            sources=sources,
            ace_metrics=ace_metrics,
            execution_time=execution_time,
            model_used=request.model or "vision_model"
        )
    
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"❌ Error processing vision query: {error_details}")
        raise HTTPException(status_code=500, detail=f"Error processing vision query: {str(e)}")


@app.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a document to the RAG system."""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        # Read file content
        file_content = await file.read()
        
        # Process document
        doc_data = rag_system.doc_processor.process_document(
            file_content, file.filename
        )
        
        if doc_data:
            # Add to search index
            success = rag_system.search_engine.add_document(doc_data)
            
            if success:
                # Save search index
                rag_system.save_search_index()
                
                return DocumentUploadResponse(
                    success=True,
                    filename=file.filename,
                    message=f"Document '{file.filename}' uploaded successfully",
                    document_count=len(rag_system.search_engine.documents)
                )
            else:
                raise HTTPException(status_code=500, detail="Failed to add document to search index")
        else:
            raise HTTPException(status_code=400, detail="Failed to process document")
    
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"❌ Error uploading document: {error_details}")
        raise HTTPException(status_code=500, detail=f"Error uploading document: {str(e)}")


@app.get("/knowledge-graph", response_model=KnowledgeGraphResponse)
async def get_knowledge_graph():
    """Get knowledge graph information."""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    kg = rag_system.context_engine.knowledge_graph
    
    # Get categories
    categories = list(set([node.category for node in kg.values()]))
    
    # Get top nodes (by confidence)
    top_nodes = sorted(
        [
            {
                "id": node_id,
                "content": node.content[:200] + "..." if len(node.content) > 200 else node.content,
                "category": node.category,
                "confidence": node.confidence,
                "usage_count": node.usage_count
            }
            for node_id, node in kg.items()
        ],
        key=lambda x: x["confidence"],
        reverse=True
    )[:10]
    
    return KnowledgeGraphResponse(
        total_nodes=len(kg),
        categories=categories,
        top_nodes=top_nodes
    )


@app.delete("/knowledge-graph")
async def clear_knowledge_graph():
    """Clear the knowledge graph."""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        # Clear in memory
        rag_system.context_engine.knowledge_graph = {}
        rag_system.context_engine.relationships = {}
        rag_system.context_engine.feedback_history = []
        
        # Delete pickle files
        import glob
        deleted_count = 0
        for pkl_file in glob.glob("ace_knowledge_graph.pkl"):
            try:
                os.remove(pkl_file)
                deleted_count += 1
            except:
                pass
        
        return {"success": True, "message": f"Knowledge graph cleared ({deleted_count} files deleted)"}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing knowledge graph: {str(e)}")


@app.get("/documents")
async def list_documents():
    """List all uploaded documents."""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    documents = [
        {
            "filename": doc.get("filename", "unknown"),
            "file_type": doc.get("file_type", "unknown"),
            "word_count": doc.get("word_count", 0),
            "upload_time": doc.get("upload_time", "")
        }
        for doc in rag_system.search_engine.documents
    ]
    
    return {
        "total_documents": len(documents),
        "documents": documents
    }


@app.delete("/documents")
async def clear_documents():
    """Clear all documents."""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        success = rag_system.clear_all_documents()
        return {"success": success, "message": "All documents cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing documents: {str(e)}")


if __name__ == "__main__":
    # Run the API server
    port = int(os.getenv("RAG_API_PORT", "8000"))
    host = os.getenv("RAG_API_HOST", "127.0.0.1")  # Use localhost by default
    
    print("=" * 60)
    print("🚀 Starting RAG API Server")
    print("=" * 60)
    print(f"📍 Server: http://{host}:{port}")
    print(f"📚 API Docs: http://{host}:{port}/docs")
    print(f"🔍 Health Check: http://{host}:{port}/")
    print("=" * 60)
    print("")
    print("💡 Make sure GROQ_API_KEY is set in your environment")
    print("   export GROQ_API_KEY='your_key_here'")
    print("")
    print("Press Ctrl+C to stop the server")
    print("")
    
    uvicorn.run(app, host=host, port=port, log_level="info")


#!/usr/bin/env python3
"""
Cursor RAG Client - Helper functions to call the RAG API from Cursor.

Usage in Cursor:
    from cursor_rag_client import query_rag, upload_document
    
    # Query the RAG system
    response = query_rag("What is the branching ratio?")
    print(response)
    
    # Upload a document
    upload_document("path/to/document.pdf")
"""

import requests
import base64
from typing import Optional, Dict, Any
import os

# Default API URL - change if your server runs on a different port
API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")


def query_rag(
    query: str,
    model: str = "llama-3.1-8b-instant",
    use_memory: bool = True,
    enable_react: bool = False,
    enable_refinement: bool = False,
    api_url: Optional[str] = None
) -> Dict[str, Any]:
    """
    Query the RAG system.
    
    Args:
        query: Your question or query
        model: Model to use (default: llama-3.1-8b-instant)
        use_memory: Use conversation memory (default: True)
        enable_react: Enable Sequential RAG Agent (default: False)
        enable_refinement: Enable response refinement (default: False)
        api_url: Custom API URL (default: http://localhost:8000)
    
    Returns:
        Dictionary with response, sources, ace_metrics, etc.
    
    Example:
        >>> result = query_rag("What is the branching ratio?")
        >>> print(result["response"])
    """
    url = (api_url or API_URL) + "/query"
    
    try:
        response = requests.post(
            url,
            json={
                "query": query,
                "model": model,
                "use_memory": use_memory,
                "enable_react": enable_react,
                "enable_refinement": enable_refinement
            },
            timeout=120  # 2 minute timeout for complex queries
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Could not connect to RAG API at {url}. "
            "Make sure the server is running: python rag_api.py"
        )
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"API error: {e.response.text}")
    except Exception as e:
        raise RuntimeError(f"Error querying RAG: {e}")


def query_rag_vision(
    query: str,
    image_path: str,
    model: Optional[str] = None,
    use_memory: bool = True,
    enable_refinement: bool = False,
    api_url: Optional[str] = None
) -> Dict[str, Any]:
    """
    Query the RAG system with an image.
    
    Args:
        query: Your question about the image
        image_path: Path to the image file
        model: Vision model to use (optional)
        use_memory: Use conversation memory (default: True)
        enable_refinement: Enable response refinement (default: False)
        api_url: Custom API URL
    
    Returns:
        Dictionary with response, sources, etc.
    
    Example:
        >>> result = query_rag_vision("What is shown in this image?", "image.jpg")
        >>> print(result["response"])
    """
    url = (api_url or API_URL) + "/vision"
    
    # Read and encode image
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode()
    
    try:
        response = requests.post(
            url,
            json={
                "query": query,
                "image_base64": image_b64,
                "image_filename": os.path.basename(image_path),
                "model": model,
                "use_memory": use_memory,
                "enable_refinement": enable_refinement
            },
            timeout=120
        )
        response.raise_for_status()
        return response.json()
    except FileNotFoundError:
        raise FileNotFoundError(f"Image file not found: {image_path}")
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Could not connect to RAG API at {url}. "
            "Make sure the server is running: python rag_api.py"
        )
    except Exception as e:
        raise RuntimeError(f"Error querying RAG vision: {e}")


def upload_document(
    file_path: str,
    api_url: Optional[str] = None
) -> Dict[str, Any]:
    """
    Upload a document to the RAG system.
    
    Args:
        file_path: Path to the document file
        api_url: Custom API URL
    
    Returns:
        Dictionary with success status and document info
    
    Example:
        >>> result = upload_document("document.pdf")
        >>> print(f"Uploaded: {result['filename']}")
    """
    url = (api_url or API_URL) + "/upload"
    
    try:
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f)}
            response = requests.post(url, files=files, timeout=60)
        response.raise_for_status()
        return response.json()
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Could not connect to RAG API at {url}. "
            "Make sure the server is running: python rag_api.py"
        )
    except Exception as e:
        raise RuntimeError(f"Error uploading document: {e}")


def get_knowledge_graph(api_url: Optional[str] = None) -> Dict[str, Any]:
    """
    Get knowledge graph information.
    
    Args:
        api_url: Custom API URL
    
    Returns:
        Dictionary with knowledge graph stats
    """
    url = (api_url or API_URL) + "/knowledge-graph"
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Could not connect to RAG API at {url}. "
            "Make sure the server is running: python rag_api.py"
        )
    except Exception as e:
        raise RuntimeError(f"Error getting knowledge graph: {e}")


def list_documents(api_url: Optional[str] = None) -> Dict[str, Any]:
    """
    List all uploaded documents.
    
    Args:
        api_url: Custom API URL
    
    Returns:
        Dictionary with list of documents
    """
    url = (api_url or API_URL) + "/documents"
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Could not connect to RAG API at {url}. "
            "Make sure the server is running: python rag_api.py"
        )
    except Exception as e:
        raise RuntimeError(f"Error listing documents: {e}")


# Example usage
if __name__ == "__main__":
    print("🧪 Testing Cursor RAG Client")
    print("=" * 50)
    
    try:
        # Test health
        print("\n1. Testing connection...")
        health = requests.get(f"{API_URL}/").json()
        print(f"   ✅ Connected! Status: {health['status']}")
        print(f"   Documents: {health['documents_loaded']}")
        print(f"   Knowledge Graph Nodes: {health['knowledge_graph_nodes']}")
        
        # Test query
        print("\n2. Testing query...")
        result = query_rag("What is the branching ratio?", enable_react=False)
        print(f"   ✅ Query successful!")
        print(f"   Response: {result['response'][:200]}...")
        print(f"   Sources: {result['sources']}")
        print(f"   Execution time: {result['execution_time']:.2f}s")
        
        # List documents
        print("\n3. Listing documents...")
        docs = list_documents()
        print(f"   Total documents: {docs['total_documents']}")
        for doc in docs['documents'][:5]:
            print(f"   - {doc['filename']}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Make sure the RAG API server is running:")
        print("   python rag_api.py")


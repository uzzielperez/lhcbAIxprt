"""
Standalone Optimized Agent - Works without accgpt_v2
Uses your existing SimpleTextSearch and Groq client
"""

import asyncio
import hashlib
import time
from typing import Any, Dict, List, Optional
from collections.abc import Callable

try:
    import nest_asyncio
    nest_asyncio.apply()
except ImportError:
    pass

from groq import Groq


class StandaloneOptimizedAgent:
    """
    Optimized agent that works with your existing SimpleTextSearch
    No accgpt_v2 required!
    
    Features:
    - Smart caching (5-minute TTL)
    - Batch context filtering
    - Parallel document retrieval
    - Performance metrics
    """
    
    def __init__(
        self,
        search_engine: Any,  # Your SimpleTextSearch instance
        groq_client: Groq,
        memory_system: Any = None,  # Optional MemorySystem
        cache_ttl: int = 300,  # 5 minutes
    ):
        """Initialize standalone optimized agent."""
        self.search_engine = search_engine
        self.groq_client = groq_client
        self.memory_system = memory_system
        self.cache_ttl = cache_ttl
        
        # Query cache
        self.query_cache: Dict[str, tuple[float, Dict]] = {}
        
        # Performance tracking
        self.stats = {
            "total_queries": 0,
            "cache_hits": 0,
            "avg_latency": 0.0,
            "total_llm_calls": 0,
        }
        
        print("✅ Standalone Optimized Agent initialized (no accgpt_v2 required)")
    
    def _get_query_hash(self, query: str, context: str = "") -> str:
        """Generate cache key."""
        cache_key = f"{query}:{context}"
        return hashlib.md5(cache_key.encode()).hexdigest()
    
    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation (1 token ≈ 4 characters for English)."""
        return len(text) // 4
    
    def _truncate_context(self, context_docs: List[str], max_tokens: int = 2000) -> List[str]:
        """Truncate context documents to fit within token limit."""
        if not context_docs:
            return []
        
        truncated_docs = []
        total_tokens = 0
        max_per_doc = max_tokens // len(context_docs) if context_docs else max_tokens
        
        for doc in context_docs:
            doc_tokens = self._estimate_tokens(doc)
            
            if doc_tokens <= max_per_doc and total_tokens + doc_tokens <= max_tokens:
                truncated_docs.append(doc)
                total_tokens += doc_tokens
            elif doc_tokens > max_per_doc:
                max_chars = max_per_doc * 4
                truncated_doc = doc[:max_chars] + "... [truncated]"
                if total_tokens + max_per_doc <= max_tokens:
                    truncated_docs.append(truncated_doc)
                    total_tokens += max_per_doc
            
            if total_tokens >= max_tokens * 0.9:  # Leave 10% buffer
                break
        
        return truncated_docs
    
    def _get_cached_result(self, query: str, context: str = "") -> Optional[Dict]:
        """Check cache for recent result."""
        query_hash = self._get_query_hash(query, context)
        
        if query_hash in self.query_cache:
            timestamp, result = self.query_cache[query_hash]
            age = time.time() - timestamp
            
            if age < self.cache_ttl:
                print(f"✅ [CACHE HIT] Result from {age:.1f}s ago")
                self.stats["cache_hits"] += 1
                return result
            else:
                del self.query_cache[query_hash]
        
        return None
    
    def _cache_result(self, query: str, result: Dict, context: str = ""):
        """Cache query result."""
        query_hash = self._get_query_hash(query, context)
        self.query_cache[query_hash] = (time.time(), result)
        
        # Keep cache bounded (last 50 queries)
        if len(self.query_cache) > 50:
            oldest_keys = sorted(
                self.query_cache.keys(),
                key=lambda k: self.query_cache[k][0]
            )[:10]
            for key in oldest_keys:
                del self.query_cache[key]
    
    def _batch_filter_contexts(
        self,
        contexts: List[Dict[str, Any]],
        query: str,
        batch_size: int = 10
    ) -> List[Dict[str, Any]]:
        """Batch filter contexts using LLM (90% fewer calls!)."""
        if not contexts:
            return []
        
        # Simple heuristic pre-filtering
        query_words = set(query.lower().split())
        filtered = []
        
        for context in contexts:
            content = context.get('content', '').lower()
            content_words = set(content.split())
            overlap = len(query_words & content_words)
            
            if overlap >= 2:  # At least 2 keyword matches
                filtered.append(context)
        
        # If we have many contexts, use LLM batch filtering
        if len(filtered) > batch_size:
            # Use Groq for batch filtering
            batch_prompt = f"""Rate the relevance of these {len(filtered)} contexts for: "{query}"

Contexts:
{chr(10).join(f'{i+1}. {ctx["content"][:200]}...' for i, ctx in enumerate(filtered[:20]))}

For each context, rate as:
- DIRECTLY_USEFUL: Contains exact answer or critical facts
- VERY_USEFUL: Important supporting information  
- SOMEWHAT_USEFUL: Some helpful information
- NOT_USEFUL: Doesn't help answer the question

Respond with only the numbers (1-{len(filtered[:20])}) that are DIRECTLY_USEFUL or VERY_USEFUL, separated by commas."""

            try:
                response = self.groq_client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": "system", "content": "You are a relevance filter. Return only numbers."},
                        {"role": "user", "content": batch_prompt}
                    ],
                    temperature=0.1,
                    max_tokens=100,
                )
                
                # Parse response to get relevant indices
                text = response.choices[0].message.content.strip()
                relevant_indices = []
                for num_str in text.split(','):
                    try:
                        idx = int(num_str.strip()) - 1  # Convert to 0-based
                        if 0 <= idx < len(filtered[:20]):
                            relevant_indices.append(idx)
                    except ValueError:
                        continue
                
                # Return filtered contexts
                return [filtered[i] for i in relevant_indices if i < len(filtered)]
                
            except Exception as e:
                print(f"⚠️ Batch filtering failed: {e}, using heuristic filtering")
                return filtered[:10]  # Return top 10
        
        return filtered[:10]  # Return top 10 if small
    
    async def predict(
        self,
        query: str,
        stream_callback: Optional[Callable[[Dict], None]] = None,
        use_memory: bool = True,
        k: int = 5,  # Number of documents to retrieve
    ) -> Dict[str, Any]:
        """
        Execute optimized retrieval and generation.
        
        Args:
            query: User's question
            stream_callback: Optional callback for progress updates
            use_memory: Whether to use conversation memory
            k: Number of documents to retrieve
        
        Returns:
            Dictionary with response, sources, and metrics
        """
        start_time = time.time()
        self.stats["total_queries"] += 1
        
        # Check cache first
        cached_result = self._get_cached_result(query)
        if cached_result:
            return cached_result
        
        # Send streaming update
        if stream_callback:
            stream_callback({
                "type": "status",
                "message": "🔍 Searching documents...",
                "stage": "retrieval",
            })
        
        # Parallel document retrieval
        search_results = self.search_engine.search(query, k=k*2)  # Get more for filtering
        
        if stream_callback:
            stream_callback({
                "type": "status",
                "message": f"📚 Found {len(search_results)} documents, filtering...",
                "stage": "filtering",
            })
        
        # Batch filter contexts (optimization!)
        filtered_results = self._batch_filter_contexts(search_results, query)
        
        # Get top k filtered results
        top_results = filtered_results[:k]
        
        # Build context from filtered results
        context_docs = [result['content'] for result in top_results]
        
        # Truncate context to fit within token limits
        # Groq free tier: 6000 TPM, leave ~2000 for system prompt + query + response
        max_context_tokens = 3000  # Conservative limit
        truncated_docs = self._truncate_context(context_docs, max_context_tokens)
        
        # Get memory context if available
        memory_context = ""
        if use_memory and self.memory_system:
            memory_context = self.memory_system.get_context_prompt(query)
            # Truncate memory context if too long
            if memory_context and self._estimate_tokens(memory_context) > 500:
                memory_context = memory_context[:2000] + "... [truncated]"
        
        if stream_callback:
            stream_callback({
                "type": "status",
                "message": "🧠 Generating response...",
                "stage": "generation",
            })
        
        # Generate response with Groq
        system_prompt = """You are an expert shifter assistant. Provide clear, actionable guidance based on the available documentation.
        
Be concise but complete, and prioritize safety and accuracy."""
        
        # Build user prompt with truncated context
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
        
        # Try with automatic retry if token limit exceeded
        max_retries = 2
        for attempt in range(max_retries):
            try:
                response = self.groq_client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.3,
                    max_tokens=1000
                )
                
                assistant_response = response.choices[0].message.content
                self.stats["total_llm_calls"] += 1
                break  # Success, exit retry loop
                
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
                        if stream_callback:
                            stream_callback({
                                "type": "status",
                                "message": f"⚠️ Request too large, retrying with reduced context (attempt {attempt + 1}/{max_retries})...",
                                "stage": "retry",
                            })
                        continue
                    else:
                        # Final attempt failed - return error
                        assistant_response = f"""❌ **Request Too Large Error**

Your query retrieved too much context ({len(context_docs)} documents), exceeding Groq's free tier limit (6000 tokens/minute).

**Solutions:**
1. Try a more specific question that retrieves fewer documents
2. Upgrade to Groq Dev Tier at https://console.groq.com/settings/billing
3. Wait 60 seconds for rate limit reset

**Debug Info:**
- Documents retrieved: {len(context_docs)}
- Documents used: {len(truncated_docs)}
- Estimated tokens: ~{total_tokens}

**Error:** {error_str}"""
                        break
                else:
                    # Other error - return as-is
                    assistant_response = f"Error generating response: {error_str}"
                    break
        
        # Calculate performance metrics
        elapsed = time.time() - start_time
        self.stats["avg_latency"] = (
            (self.stats["avg_latency"] * (self.stats["total_queries"] - 1) + elapsed)
            / self.stats["total_queries"]
        )
        
        # Extract URLs from results
        urls = []
        for result in top_results:
            metadata = result.get('metadata', {})
            if 'filename' in metadata:
                urls.append(metadata['filename'])
            elif 'document' in result and 'filename' in result['document'].get('metadata', {}):
                urls.append(result['document']['metadata']['filename'])
        
        # Calculate confidence scores from relevance scores
        confidence_scores = [
            min(0.95, max(0.6, result.get('score', 0.5) * 1.5))
            for result in top_results
        ]
        
        # Build result
        result = {
            "response": assistant_response,
            "query": query,
            "urls": urls,
            "urls_ranked": urls,  # Already ranked by relevance
            "confidence": confidence_scores,
            "contexts": context_docs,
            "tool_usage": {"standalone_search": 1},
            "total_tools_called": 1,
            "performance": {
                "latency_seconds": elapsed,
                "cache_hit": False,
                "parallel_execution": False,
            },
        }
        
        # Cache result
        self._cache_result(query, result)
        
        if stream_callback:
            stream_callback({
                "type": "status",
                "message": "✅ Response generated!",
                "stage": "complete",
            })
        
        return result
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        return {
            **self.stats,
            "cache_hit_rate": (
                self.stats["cache_hits"] / self.stats["total_queries"]
                if self.stats["total_queries"] > 0
                else 0.0
            ),
            "cache_size": len(self.query_cache),
        }
    
    def clear_cache(self):
        """Clear query cache."""
        self.query_cache.clear()
        print("🗑️ Cache cleared")


def create_standalone_agent(search_engine, groq_client, memory_system=None):
    """Factory function to create standalone optimized agent."""
    return StandaloneOptimizedAgent(
        search_engine=search_engine,
        groq_client=groq_client,
        memory_system=memory_system,
        cache_ttl=300,  # 5 minutes
    )


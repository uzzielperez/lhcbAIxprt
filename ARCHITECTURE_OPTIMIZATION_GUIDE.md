# Architecture Optimization Guide

## Current System Overview

Your system implements a **sophisticated multi-modal RAG architecture** with:

### Core Components
1. **Sequential AccGPT Agent** - Iterative document retrieval with query rephrasing
2. **GraphRAG Integration** - Graph-based knowledge retrieval using entity relationships
3. **MCP Server Tools** - Specialized agents for external systems (Indico, GitLab, Jira, CDS)
4. **Hybrid LangGraph Orchestrator** - Central routing and synthesis

### GraphRAG Architecture

**Yes, GraphRAG is heavily involved!** Your system uses it for:
- Graph-based entity extraction and community detection
- Semantic relationship traversal
- Complementary retrieval alongside traditional vector search

## Performance Bottlenecks & Solutions

### 1. **Latency Issues**

#### Current Bottlenecks:
- **Sequential tool execution**: Tools run one after another
- **Multiple LLM calls**: Routing → Tool calls → Filtering → Synthesis
- **Context filtering overhead**: Individual LLM calls per context
- **No caching**: Repeated queries re-compute everything

#### Solutions:

##### A. **Parallel Tool Execution** (High Impact)
```python
# Current: Sequential
response1 = accgpt_tool.invoke(query)
response2 = graphrag_tool.invoke(query)
response3 = mcp_tool.invoke(query)

# Optimized: Parallel
async def parallel_retrieval():
    tasks = [
        accgpt_tool.ainvoke(query),
        graphrag_tool.ainvoke(query),
        mcp_tool.ainvoke(query)
    ]
    return await asyncio.gather(*tasks)
```

##### B. **Batch Context Filtering** (Medium Impact)
```python
# Current: One LLM call per context (N calls)
for context in contexts:
    relevance = llm.invoke(relevance_prompt(context))

# Optimized: Batch processing (1 call)
batch_prompt = create_batch_relevance_prompt(contexts)
relevances = llm.invoke(batch_prompt)
```

##### C. **Smart Caching** (High Impact)
```python
from functools import lru_cache
import hashlib

@lru_cache(maxsize=100)
def get_cached_retrieval(query_hash, tool_name):
    # Cache retrieval results for 5 minutes
    return cached_results
```

### 2. **Agentic Loop Optimization**

#### Current Issues:
- **Excessive iterations**: Sequential AccGPT makes up to 5 calls
- **No early stopping**: Continues even with sufficient information
- **Redundant tool calls**: Same tool called multiple times with similar queries

#### Solutions:

##### A. **Dynamic Stopping Criteria**
```python
class SmartStoppingCriteria:
    def should_stop(self, accumulated_contexts, query, min_calls=1, max_calls=5):
        if len(accumulated_contexts) < min_calls:
            return False
        
        # Check information completeness with LLM
        completeness_score = self.assess_completeness(accumulated_contexts, query)
        
        if completeness_score > 0.8:  # 80% confidence
            return True
        
        if len(accumulated_contexts) >= max_calls:
            return True
        
        return False
```

##### B. **Intelligent Query Routing**
```python
class AdaptiveRouter:
    """Routes based on query complexity and historical performance"""
    
    def route(self, query, user_context):
        complexity = self.analyze_complexity(query)
        
        if complexity == "simple":
            # Single AccGPT call sufficient
            return ["accgpt"]
        elif complexity == "factual":
            # GraphRAG + AccGPT
            return ["accgpt", "graphrag"]
        elif complexity == "external_data":
            # MCP servers needed
            return ["accgpt", "graphrag", "mcp_indico"]
        else:
            # Full comprehensive search
            return ["accgpt", "graphrag", "mcp_servers"]
```

##### C. **Progressive Refinement**
```python
class ProgressiveRefinement:
    """Start broad, refine if needed"""
    
    async def retrieve(self, query):
        # Stage 1: Fast initial retrieval (1 call each)
        initial_results = await self.quick_retrieval(query)
        
        # Stage 2: Assess if refinement needed
        if self.needs_refinement(initial_results, query):
            refined_results = await self.targeted_refinement(
                query, initial_results
            )
            return self.merge_results(initial_results, refined_results)
        
        return initial_results
```

### 3. **Context Filtering Optimization**

#### Current Approach:
- LLM-based relevance scoring (expensive)
- Sequential processing
- No pre-filtering

#### Optimized Approach:

##### A. **Hybrid Filtering Pipeline**
```python
class HybridContextFilter:
    def filter(self, contexts, query):
        # Stage 1: Fast heuristic filtering (remove obvious noise)
        candidates = self.heuristic_filter(contexts, query)
        
        # Stage 2: Embedding similarity (fast, GPU-accelerated)
        semantic_matches = self.embedding_filter(candidates, query, top_k=20)
        
        # Stage 3: Cross-encoder reranking (precise but expensive)
        if len(semantic_matches) <= 10:
            return self.cross_encoder_rerank(semantic_matches, query)
        
        # Stage 4: LLM filtering only for borderline cases
        high_confidence, borderline = self.split_by_confidence(semantic_matches)
        llm_filtered = self.llm_filter(borderline, query)
        
        return high_confidence + llm_filtered
    
    def heuristic_filter(self, contexts, query):
        """Remove obviously irrelevant contexts"""
        filtered = []
        query_keywords = set(query.lower().split())
        
        for context in contexts:
            # Basic keyword overlap
            context_keywords = set(context.lower().split())
            overlap = len(query_keywords & context_keywords)
            
            if overlap >= 2:  # At least 2 keyword matches
                filtered.append(context)
        
        return filtered
```

##### B. **Batch LLM Processing**
```python
async def batch_llm_filter(self, contexts, query, batch_size=10):
    """Process multiple contexts in one LLM call"""
    results = []
    
    for i in range(0, len(contexts), batch_size):
        batch = contexts[i:i + batch_size]
        
        # Single prompt for all contexts in batch
        prompt = f"""Rate the relevance of these contexts to the query: "{query}"
        
{chr(10).join(f'[Context {j+1}]: {ctx[:200]}...' for j, ctx in enumerate(batch))}

Respond with JSON: {{"results": [{{"id": 1, "relevance": "HIGH/MEDIUM/LOW"}}, ...]}}"""
        
        response = await self.llm.ainvoke(prompt)
        results.extend(self.parse_batch_results(response))
    
    return results
```

### 4. **GraphRAG Optimization**

#### Current Issues:
- GraphRAG query enhancement happens for every query
- No caching of graph traversals
- Full graph search even for simple queries

#### Solutions:

##### A. **Graph Query Optimization**
```python
class OptimizedGraphRAG:
    def __init__(self, graphrag_search):
        self.graphrag = graphrag_search
        self.query_cache = TTLCache(maxsize=100, ttl=300)  # 5 min cache
        self.entity_cache = {}
    
    async def search(self, query, user):
        # Check cache first
        cache_key = self.get_cache_key(query, user.chat_history)
        if cache_key in self.query_cache:
            return self.query_cache[cache_key]
        
        # Determine search depth based on query complexity
        search_depth = self.determine_depth(query)
        
        # Use cached entity embeddings if available
        entities = self.extract_or_cache_entities(query)
        
        # Parallel community and entity search
        community_results, entity_results = await asyncio.gather(
            self.graphrag.community_search(query, depth=search_depth),
            self.graphrag.entity_search(entities, depth=search_depth)
        )
        
        results = self.merge_results(community_results, entity_results)
        self.query_cache[cache_key] = results
        
        return results
    
    def determine_depth(self, query):
        """Adaptive search depth"""
        if self.is_simple_query(query):
            return 1  # Single hop
        elif self.is_complex_query(query):
            return 3  # Three hops
        else:
            return 2  # Default
```

##### B. **Incremental Graph Updates**
```python
class IncrementalGraphRAG:
    """Update graph incrementally instead of full rebuild"""
    
    def update_graph(self, new_documents):
        # Extract new entities and relationships
        new_entities = self.extract_entities(new_documents)
        new_relationships = self.extract_relationships(new_documents)
        
        # Merge with existing graph (fast)
        self.graph.add_nodes(new_entities)
        self.graph.add_edges(new_relationships)
        
        # Incremental community detection only for affected subgraphs
        affected_communities = self.find_affected_communities(new_entities)
        self.recompute_communities(affected_communities)
```

### 5. **MCP Server Optimization**

#### Current Issues:
- Individual relevance checking per server (multiple LLM calls)
- Sequential server execution
- No connection pooling

#### Solutions:

##### A. **Batch Relevance Routing**
```python
class BatchedMCPRouter:
    async def route_query(self, query, available_servers):
        # Single LLM call for all servers
        prompt = f"""Which of these servers are relevant for: "{query}"?
        
Available servers:
{chr(10).join(f'- {s.name}: {s.description}' for s in available_servers)}

Respond with JSON: {{"relevant_servers": ["server1", "server2", ...]}}"""
        
        response = await self.llm.ainvoke(prompt)
        selected = self.parse_selection(response)
        
        # Parallel execution of selected servers
        tasks = [
            server.execute(query) 
            for server in available_servers 
            if server.name in selected
        ]
        
        return await asyncio.gather(*tasks)
```

##### B. **Connection Pooling**
```python
class MCPConnectionPool:
    def __init__(self, max_connections=5):
        self.pools = {}
        self.max_connections = max_connections
    
    async def get_connection(self, server_name):
        if server_name not in self.pools:
            self.pools[server_name] = asyncio.Queue(maxsize=self.max_connections)
            # Pre-create connections
            for _ in range(self.max_connections):
                conn = await self.create_connection(server_name)
                await self.pools[server_name].put(conn)
        
        return await self.pools[server_name].get()
    
    async def release_connection(self, server_name, connection):
        await self.pools[server_name].put(connection)
```

## Recommended Implementation Order

### Phase 1: Quick Wins (1-2 days)
1. **Parallel tool execution** - Biggest latency improvement
2. **Query result caching** - Reduce redundant computation
3. **Batch context filtering** - Reduce LLM calls

### Phase 2: Medium Complexity (3-5 days)
4. **Adaptive routing** - Smarter tool selection
5. **Progressive refinement** - Early stopping
6. **Hybrid filtering pipeline** - Faster, cheaper filtering

### Phase 3: Advanced Optimization (1-2 weeks)
7. **GraphRAG query optimization** - Graph-specific improvements
8. **MCP connection pooling** - Better external system integration
9. **Incremental updates** - Faster knowledge base updates

## Performance Targets

### Current Performance (Estimated):
- **Average query latency**: 10-15 seconds
- **AccGPT calls per query**: 3-5
- **LLM calls per query**: 15-25
- **Context filtering time**: 3-5 seconds

### Optimized Performance (Target):
- **Average query latency**: 3-5 seconds (60-70% improvement)
- **AccGPT calls per query**: 1-3 (40% reduction)
- **LLM calls per query**: 5-10 (60% reduction)
- **Context filtering time**: 0.5-1 second (80% improvement)

## Monitoring & Metrics

```python
class PerformanceMonitor:
    def track_query(self, query_id):
        return {
            "query_id": query_id,
            "total_latency": 0,
            "tool_latencies": {},
            "llm_calls": 0,
            "cache_hits": 0,
            "contexts_filtered": 0,
            "tools_used": []
        }
    
    def report(self):
        return {
            "avg_latency": self.calculate_avg_latency(),
            "cache_hit_rate": self.cache_hits / self.total_queries,
            "avg_tools_per_query": self.calculate_avg_tools(),
            "bottlenecks": self.identify_bottlenecks()
        }
```

## Next Steps

1. **Profile current system**: Measure actual latencies
2. **Implement parallel execution**: Biggest immediate impact
3. **Add caching layer**: Quick win for repeated queries
4. **Optimize context filtering**: Reduce LLM dependency
5. **Monitor and iterate**: Track improvements

Would you like me to implement any of these optimizations?



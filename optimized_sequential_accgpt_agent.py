# ruff: noqa: FBT001, FBT002

"""
Optimized Sequential AccGPT Agent - Enhanced with caching and early stopping.

Key optimizations:
1. Smart early stopping based on information completeness
2. Query result caching with TTL
3. Reduced max calls (3 instead of 5)
4. Information completeness assessment
5. Duplicate detection before retrieval
"""

import hashlib
import time
from functools import lru_cache
from typing import Any

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.memory import ConversationBufferMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class SequentialAccGPTInput(BaseModel):
    """Input for Optimized Sequential AccGPT agent."""

    query: str = Field(
        description="The original query that requires sequential AccGPT retrieval with smart early stopping."
    )
    context: str = Field(
        default="", description="Optional context from previous retrieval steps"
    )


class OptimizedSequentialAccGPTAgent:
    """Enhanced ReAct-style agent with smart stopping and caching.

    Optimizations:
    - Intelligent early stopping based on information completeness
    - Query result caching (5-minute TTL)
    - Reduced maximum calls (1-3 instead of 1-5)
    - Completeness scoring to avoid redundant calls
    """

    def __init__(
        self,
        accgpt: Any,
        config: dict[str, Any],
        user: Any,
        max_calls: int = 3,  # Reduced from 5
        stream_callback: Any = None,
        cache_ttl: int = 300,  # 5 minutes
    ) -> None:
        """Initialize the optimized sequential AccGPT agent."""
        self.accgpt = accgpt
        self.config = config
        self.user = user
        self.max_calls = max_calls
        self.stream_callback = stream_callback
        self.cache_ttl = cache_ttl
        self.calls_made = 0
        self.retrieved_urls: list[str] = []
        self.retrieved_contexts: list[str] = []
        self.retrieved_url_chunks: set[tuple[str, float]] = set()
        self.total_docs_retrieved = 0
        self.duplicates_removed = 0
        
        # Query cache: {query_hash: (timestamp, result)}
        self.query_cache: dict[str, tuple[float, dict]] = {}

        # Initialize LLM
        print(
            f"🔍 [DEBUG] Initializing optimized LLM with model: {config['agentic_rag']['agentic_groq_model']}"
        )
        self.llm = ChatOpenAI(
            api_key=config["api"]["groq_api"]["api_key"],
            base_url=config["api"]["groq_api"]["base_url"],
            model=config["agentic_rag"]["agentic_groq_model"],
            temperature=config["llm"]["generate_params"]["temperature"],
            max_tokens=config["llm"]["generate_params"]["max_new_tokens"],
            model_kwargs={
                "tool_choice": "auto",
                "parallel_tool_calls": False,
            },
        )

        # Initialize lightweight LLM for completeness checking
        self.completeness_llm = ChatOpenAI(
            api_key=config["api"]["groq_api"]["api_key"],
            base_url=config["api"]["groq_api"]["base_url"],
            model=config["api"]["groq_api"]["model"],  # Fast model
            temperature=0.1,
            max_tokens=100,
        )

        # Initialize memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            input_key="input",
            output_key="output",
        )

        # Create tools and agent
        self.accgpt_tools = [self._create_accgpt_tool()]
        self.agent_executor = self._initialize_agent()
        self.tool = self._create_langchain_tool()

    def _get_query_hash(self, query: str) -> str:
        """Generate hash for query caching."""
        # Include recent chat history in hash for context-aware caching
        chat_context = ""
        if len(self.user.chat_history["A"]) > 0:
            recent_qa = self.user.format_user_chat_history(2, questions_only=False)
            chat_context = str(recent_qa)
        
        cache_key = f"{query}:{chat_context}"
        return hashlib.md5(cache_key.encode()).hexdigest()

    def _get_cached_result(self, query: str) -> dict | None:
        """Check if query result is in cache and still valid."""
        query_hash = self._get_query_hash(query)
        
        if query_hash in self.query_cache:
            timestamp, result = self.query_cache[query_hash]
            age = time.time() - timestamp
            
            if age < self.cache_ttl:
                print(f"✅ [CACHE HIT] Using cached result (age: {age:.1f}s)")
                return result
            else:
                # Expired, remove from cache
                del self.query_cache[query_hash]
        
        return None

    def _cache_result(self, query: str, result: dict) -> None:
        """Cache query result with timestamp."""
        query_hash = self._get_query_hash(query)
        self.query_cache[query_hash] = (time.time(), result)
        
        # Clean old entries (keep last 100)
        if len(self.query_cache) > 100:
            oldest_keys = sorted(
                self.query_cache.keys(),
                key=lambda k: self.query_cache[k][0]
            )[:20]
            for key in oldest_keys:
                del self.query_cache[key]

    def _assess_completeness(self, contexts: list[str], query: str) -> float:
        """Assess if we have enough information to answer the query.
        
        Returns:
            Score between 0.0 and 1.0 indicating information completeness
        """
        if not contexts:
            return 0.0
        
        try:
            # Create assessment prompt
            contexts_preview = "\n\n".join(
                f"Context {i+1}: {ctx[:200]}..." 
                for i, ctx in enumerate(contexts[:3])  # Check first 3 contexts
            )
            
            prompt = f"""Based on these retrieved contexts, can you confidently answer this question?

Question: {query}

Retrieved Information:
{contexts_preview}

Rate completeness from 0-10:
- 0-3: Cannot answer, missing critical information
- 4-6: Partial answer possible, significant gaps remain  
- 7-8: Can provide good answer, minor details missing
- 9-10: Complete information to fully answer the question

Respond with ONLY a number 0-10."""

            response = self.completeness_llm.invoke([{"role": "user", "content": prompt}])
            score_text = response.content.strip()
            
            # Extract numeric score
            score = float(score_text.split()[0])  # Get first number
            normalized_score = score / 10.0
            
            print(f"📊 Information completeness score: {normalized_score:.2f}")
            return normalized_score
            
        except Exception as e:
            print(f"⚠️ Completeness assessment failed: {e}, assuming incomplete")
            return 0.3  # Default to incomplete

    def _should_stop_early(self) -> bool:
        """Determine if we should stop early based on accumulated information."""
        # Must make at least 1 call
        if self.calls_made < 1:
            return False
        
        # Check if we have sufficient contexts
        if len(self.retrieved_contexts) < 2:
            return False  # Need at least 2 contexts
        
        # Assess information completeness
        completeness = self._assess_completeness(
            self.retrieved_contexts,
            self.user.chat_history["Q"][-1] if self.user.chat_history["Q"] else ""
        )
        
        # Stop if we have high confidence (>0.7) OR reached max calls
        if completeness > 0.7:
            print(f"✅ Early stopping: High completeness ({completeness:.2f}) after {self.calls_made} calls")
            return True
        
        if self.calls_made >= self.max_calls:
            print(f"🛑 Stopping: Max calls reached ({self.max_calls})")
            return True
        
        return False

    def _create_accgpt_tool(self) -> Any:
        """Create optimized AccGPT tool with early stopping."""

        @tool("retrieve", return_direct=False)
        def retrieve(query: str) -> str:
            """Retrieve information from CERN documents using AccGPT.

            Args:
                query: The search query for CERN documentation

            Returns:
                Retrieved information from CERN documents
            """
            try:
                # Check if we should stop early
                if self._should_stop_early():
                    return "STOP: Sufficient information already retrieved."

                # Send streaming update
                if self.stream_callback:
                    self.stream_callback(
                        {
                            "type": "accgpt_call",
                            "message": f"   📚 AccGPT Call #{self.calls_made + 1}: {query[:50]}{'...' if len(query) > 50 else ''}",
                            "stage": "accgpt_retrieval",
                            "query": query,
                        }
                    )

                # Call AccGPT retrieve
                result = self.accgpt.retrieve(self.user, query)

                # Track docs retrieved
                self.total_docs_retrieved += len(result.get("urls", []))

                # Extract URLs with duplicate detection
                if "urls" in result and "chunk_nbs" in result:
                    new_urls = result["urls"]
                    new_chunk_nbs = result.get("chunk_nbs", [])

                    for i, url in enumerate(new_urls):
                        chunk_nb = (
                            new_chunk_nbs[i]
                            if new_chunk_nbs and i < len(new_chunk_nbs)
                            else 0.0
                        )
                        url_chunk_pair = (url, chunk_nb)

                        if url_chunk_pair not in self.retrieved_url_chunks:
                            self.retrieved_url_chunks.add(url_chunk_pair)
                            self.retrieved_urls.append(url)
                        else:
                            self.duplicates_removed += 1

                # Extract contexts
                if "context" in result:
                    full_context = result["context"]
                    individual_contexts = full_context.split("\n\n-\n\n")

                    for context in individual_contexts:
                        if context.strip():
                            self.retrieved_contexts.append(context.strip())

                self.calls_made += 1
                return result.get("context", "No context retrieved")

            except Exception as e:
                return f"Error retrieving from AccGPT: {e}"

        retrieve.description = "Retrieve information from CERN documents using AccGPT with smart early stopping."
        return retrieve

    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Create optimized prompt template with early stopping guidance."""
        try:
            from accgpt_v2.llm import extract_llm_header

            database = self.config["path"]["emb_data_path"]
            date_header = extract_llm_header(database, system_type="agentic")
        except Exception as e:
            print(f"⚠️ Could not get date context: {e}")
            date_header = "Current date information not available."

        system_prompt = f"""{date_header}

You are an expert CERN information retrieval agent optimized for efficient, focused searches.

OPTIMIZED SEARCH STRATEGY (1-{self.max_calls} strategic calls):

1. ASSESS BEFORE SEARCHING:
   - What specific information is needed?
   - Can this be answered with 1-2 focused searches?
   - What are the most important aspects?

2. QUALITY OVER QUANTITY:
   - Prefer fewer, well-targeted searches over many broad ones
   - Each search should have a clear, specific purpose
   - Stop when you have sufficient information to answer completely

3. EARLY STOPPING:
   - After each search, assess: "Can I answer the question now?"
   - If yes, provide your answer immediately
   - If no, identify the specific missing piece and target it
   - Maximum {self.max_calls} calls - make each count

4. STRATEGIC QUERY FORMULATION:
   - Be specific and targeted
   - Use CERN terminology and project names
   - Focus on the core information need

5. STOPPING CRITERIA:
   - You have clear, direct answers to all parts of the question
   - Multiple sources confirm the same information  
   - Further searches would be redundant
   - You've reached {self.max_calls} calls

IMPORTANT RULES:
- Make at least 1 AccGPT call using the retrieve tool
- Stop as soon as you have sufficient information
- Be efficient - quality searches, not quantity
- Provide comprehensive synthesis of what you found

Available tool: retrieve - Use this strategically to search CERN documentation"""

        return ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder("agent_scratchpad"),
            ]
        )

    def _initialize_agent(self) -> AgentExecutor:
        """Initialize the optimized agent executor."""
        try:
            prompt = self._create_prompt_template()

            agent = create_tool_calling_agent(
                llm=self.llm,
                tools=self.accgpt_tools,
                prompt=prompt,
            )

            return AgentExecutor(
                agent=agent,
                tools=self.accgpt_tools,
                memory=self.memory,
                max_iterations=8,  # Reduced from 10
                early_stopping_method="generate",
                handle_parsing_errors="Continue with available information and provide your best answer.",
                verbose=False,
                return_intermediate_steps=True,
                max_execution_time=45,  # Reduced from 60
            )

        except Exception as e:
            print(f"⚠️ Failed to initialize Optimized Sequential AccGPT agent: {e}")
            raise

    def _create_langchain_tool(self) -> Any:
        """Create the main LangChain tool."""

        @tool(
            "optimized_sequential_accgpt_agent",
            args_schema=SequentialAccGPTInput,
            return_direct=False,
        )
        def sequential_accgpt_tool(query: str, context: str = "") -> str:
            return self._run(query, context)

        sequential_accgpt_tool.description = """Optimized Sequential AccGPT Agent - Smart iterative retrieval with early stopping.

Features:
- Makes 1-3 strategic AccGPT calls (optimized from 1-5)
- Intelligent early stopping based on information completeness
- Query result caching (5-minute TTL)
- Focused, efficient searches over exhaustive exploration

Use when you need thorough but efficient AccGPT retrieval."""

        return sequential_accgpt_tool

    def _run(self, query: str, context: str = "") -> str:
        """Execute the optimized sequential AccGPT agent."""
        start_time = time.time()
        
        # Check cache first
        cached_result = self._get_cached_result(query)
        if cached_result:
            return cached_result["response"]
        
        print(f"🔄 [Optimized Sequential AccGPT] Starting for: {query[:50]}...")

        # Reset state
        self.calls_made = 0
        self.retrieved_urls = []
        self.retrieved_contexts = []
        self.retrieved_url_chunks = set()
        self.total_docs_retrieved = 0
        self.duplicates_removed = 0
        self.memory.clear()

        # Populate memory with chat history
        if len(self.user.chat_history["A"]) > 0:
            from langchain_core.messages import AIMessage, HumanMessage

            k_pairs = self.user.config.rag.k_last_qa_pairs
            chat_messages = self.user.format_user_chat_history(
                k_pairs, questions_only=False
            )

            for msg in chat_messages:
                if msg["role"] == "user":
                    self.memory.chat_memory.add_message(
                        HumanMessage(content=msg["content"])
                    )
                elif msg["role"] == "assistant":
                    self.memory.chat_memory.add_message(
                        AIMessage(content=msg["content"])
                    )

        try:
            # Prepare input
            agent_input = query
            if context.strip():
                agent_input = f"Context: {context}\n\nQuestion: {query}"

            # Execute agent
            result = self.agent_executor.invoke({"input": agent_input})
            final_answer = result["output"]
            intermediate_steps = result.get("intermediate_steps", [])

            # Format response
            response_parts = [
                f"Optimized Sequential AccGPT Agent - {len(self.retrieved_contexts)} contexts from {self.calls_made} efficient searches:",
                "",
                "=== Agent's Analysis ===",
                final_answer.strip(),
                "",
                "=== Raw Contexts ===",
                "",
            ]

            for i, ctx in enumerate(self.retrieved_contexts, 1):
                response_parts.extend([f"=== Context {i} ===", ctx.strip(), ""])

            if self.duplicates_removed > 0:
                response_parts.append(
                    f"(Removed {self.duplicates_removed} duplicate documents)"
                )

            execution_time = time.time() - start_time
            print(
                f"✅ [Optimized Sequential AccGPT] Completed in {execution_time:.2f}s with {self.calls_made} calls"
            )
            print(
                f"📄 Retrieved {len(self.retrieved_contexts)} contexts from {len(self.retrieved_urls)} unique documents"
            )
            
            response_text = "\n".join(response_parts)
            
            # Cache the result
            self._cache_result(query, {"response": response_text})
            
            return response_text

        except Exception as e:
            execution_time = time.time() - start_time
            print(f"❌ [Optimized Sequential AccGPT] Failed after {execution_time:.2f}s: {e}")
            return f"Optimized Sequential AccGPT Agent error: {e!s}"

    def reset(self) -> None:
        """Reset the agent state."""
        if self.memory:
            self.memory.clear()
        self.calls_made = 0
        self.retrieved_urls = []
        self.retrieved_contexts = []
        self.retrieved_url_chunks = set()
        self.total_docs_retrieved = 0
        self.duplicates_removed = 0

    @property
    def urls(self) -> list[str]:
        """Get retrieved URLs."""
        return self.retrieved_urls.copy()

    @property
    def contexts(self) -> list[str]:
        """Get retrieved contexts."""
        return self.retrieved_contexts.copy()



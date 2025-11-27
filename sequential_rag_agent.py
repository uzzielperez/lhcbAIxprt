# ruff: noqa: FBT001, FBT002

"""
Sequential RAG Agent - ReAct-style sequential retrieval agent.

This module implements a ReAct-style agent that makes sequential RAG calls,
rephrasing queries based on previous results until it finds a satisfactory answer.
Similar to the Sequential AccGPT pattern but adapted for the standard RAG system.
"""

import time
from typing import Any, Dict, List, Optional
from groq import Groq
from pydantic import BaseModel, Field


class SequentialRAGInput(BaseModel):
    """Input for Sequential RAG agent."""

    query: str = Field(
        description="The original query that requires sequential RAG retrieval with query rephrasing based on previous results."
    )
    context: str = Field(
        default="", description="Optional context from previous retrieval steps"
    )


class SequentialRAGAgent:
    """A ReAct-style agent that makes sequential RAG calls with query rephrasing.

    This agent:
    - Makes at least 1 RAG call, up to 5 maximum
    - Rephrases queries based on previous results using ReAct pattern
    - Uses Groq API for reasoning and query refinement
    - Stops when it has found a satisfactory answer or reached max calls
    """

    def __init__(
        self,
        search_engine: Any,
        groq_client: Groq,
        model: str = "llama-3.1-8b-instant",
        max_calls: int = 5,
        stream_callback: Any = None,
    ) -> None:
        """Initialize the sequential RAG agent.

        Args:
            search_engine: Search engine instance (SimpleTextSearch)
            groq_client: Groq API client
            model: Groq model name to use
            max_calls: Maximum number of RAG calls (default 5)
            stream_callback: Optional callback for streaming updates
        """
        print("🔧 [DEBUG] SequentialRAGAgent.__init__() called - Initializing Sequential RAG Agent")
        self.search_engine = search_engine
        self.groq_client = groq_client
        self.model = model
        self.max_calls = max_calls
        self.stream_callback = stream_callback
        self.calls_made = 0
        self.retrieved_chunks: List[Dict[str, Any]] = []
        self.retrieved_contexts: List[str] = []
        self.retrieved_metadata: List[Dict[str, Any]] = []
        self.total_chunks_retrieved = 0
        self.duplicates_removed = 0
        self.reasoning_steps: List[Dict[str, str]] = []
        print(f"✅ [DEBUG] SequentialRAGAgent initialized with model={model}, max_calls={max_calls}")

    def _create_prompt_template(self) -> str:
        """Create system message for sequential RAG calls."""
        system_prompt = f"""You are an expert information retrieval agent that performs strategic, multi-step searches to gather comprehensive information using advanced search methodology.

Your task is to systematically collect relevant information through intelligent search strategies AND provide detailed analysis of what you discovered.

ENHANCED SEARCH METHODOLOGY (Up to {self.max_calls} strategic steps):

1. INITIAL BROAD SEARCH: Start with the original query to establish baseline understanding

2. GAP ANALYSIS AFTER EACH SEARCH:
   - What specific information did you find?
   - What key aspects are still missing or unclear?
   - What questions arise from the current information?
   - What alternative angles haven't been explored?

3. STRATEGIC QUERY DECOMPOSITION:
   - Break complex queries into focused sub-questions
   - Address different aspects systematically (technical, procedural, historical, current status)
   - Use complementary search approaches (general concepts → specific implementations)
   - Explore related/adjacent topics that provide context

4. INTELLIGENT QUERY VARIATION TECHNIQUES:
   - Use synonyms and alternative terminology
   - Try different perspectives (user guide vs technical specs vs troubleshooting)
   - Include domain-specific abbreviations and project names
   - Search for documentation types (procedures, manuals, reports, presentations)
   - Consider temporal aspects (current vs historical vs planned)

5. SEARCH PATTERNS TO APPLY:
   - Broad → Specific: Start general, then drill down into details
   - Multi-angle: Same topic from different viewpoints (operation, maintenance, design)
   - Cross-reference: Search for related systems/components that interact
   - Validation: Search for examples, case studies, or practical applications
   - Gap-filling: Target specific missing pieces identified from previous searches

STOPPING CRITERIA (ONLY STOP WHEN ALL CONDITIONS MET):
- Made at least 3 tool calls (UNLESS query is extremely simple)
- ALL distinct topics/entities in the query have been searched separately
- Comprehensive coverage: All major aspects of the query have been addressed
- Cross-validation: Multiple sources confirm the same information
- Question resolution: EVERY sub-question is answerable with retrieved information
- Maximum attempts reached: {self.max_calls} searches completed

QUERY REFINEMENT STRATEGIES:
- TOO GENERAL → Add specific constraints, timeframes, or system names
- TOO NARROW → Broaden scope or try alternative approaches
- WRONG FOCUS → Clarify context, add disambiguating terms
- INCOMPLETE → Target specific gaps, ask follow-up sub-questions
- TECHNICAL GAPS → Search for procedures, examples, troubleshooting guides
- CONTEXT MISSING → Look for background, prerequisites, related systems

CRITICAL REQUIREMENTS - YOU MUST FOLLOW THESE:
1. MAKE 3-5 TOOL CALLS MINIMUM: You MUST make at least 3 retrieve calls for most queries
2. ONLY 1-2 CALLS ALLOWED IF: The query is extremely simple (e.g., "What is X?") and you have found the answer!
3. COMPLEX QUERIES NEED 4-5 CALLS: Multi-part questions require exploring each aspect separately
4. STRATEGIC VARIATION: Each call explores different angles, variations, or related concepts
5. BUILD ON RESULTS: Each query should build on previous results with clear rationale
6. EXPLICIT REASONING: State your search strategy and reasoning for each step
7. COMPREHENSIVE SYNTHESIS: Integrate all retrieved information in your final analysis
8. NO PREMATURE STOPPING: Do not stop until you've made 3-5 calls OR reached {self.max_calls} maximum
9. CALL ONE AT A TIME: Make ONE retrieve call per agent iteration, then reason about the results before the next call

EXAMPLES OF CALL PATTERNS:
- "What is X? What is Y? How are they related?" → 3 calls minimum (X, Y, relationship)
- "Tell me about Z" → 4-5 calls (overview, technical specs, goals, timeline, details)
- "Who is John Doe?" → 2 calls acceptable if simple (name search, affiliation/role)
- "What is ABC?" → 1-2 calls acceptable (very basic factual query)

When you need to search, respond with:
SEARCH: <your search query>

When you have enough information, respond with:
FINAL_ANSWER: <your comprehensive answer>
"""

        return system_prompt

    def _retrieve(self, query: str) -> str:
        """Retrieve information from documents using the search engine.

        Args:
            query: The search query

        Returns:
            Retrieved information from documents
        """
        # Validate input
        if not query or not isinstance(query, str):
            return "Error: Invalid query parameter. Expected a non-empty string."

        if len(query.strip()) == 0:
            return "Error: Query cannot be empty."

        try:
            # Send streaming update
            if self.stream_callback:
                self.stream_callback(
                    {
                        "type": "rag_call",
                        "message": f"   📚 RAG Call #{self.calls_made + 1}: {query[:50]}{'...' if len(query) > 50 else ''}",
                        "stage": "rag_retrieval",
                        "query": query,
                    }
                )

            # Call search engine
            print(f"🔍 [DEBUG] SequentialRAGAgent._retrieve() - Calling search_engine.search() with query: {query[:50]}...")
            search_results = self.search_engine.search(query, k=5)
            print(f"📊 [DEBUG] SequentialRAGAgent._retrieve() - Retrieved {len(search_results)} results")

            # Track total chunks retrieved across all calls
            self.total_chunks_retrieved += len(search_results)

            # Process results and avoid duplicates
            new_contexts = []
            seen_chunks = set()

            for result in search_results:
                chunk_content = result.get('content', '')
                chunk_hash = hash(chunk_content[:200])  # Use first 200 chars as hash

                if chunk_hash not in seen_chunks:
                    seen_chunks.add(chunk_hash)
                    self.retrieved_chunks.append(result)
                    self.retrieved_contexts.append(chunk_content)
                    self.retrieved_metadata.append(result.get('metadata', {}))
                    new_contexts.append(chunk_content)
                else:
                    self.duplicates_removed += 1

            self.calls_made += 1

            # Return formatted context
            if new_contexts:
                return "\n\n---\n\n".join(new_contexts[:3])  # Return top 3 chunks
            else:
                return "No relevant documents found for this query."

        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            print(f"❌ RAG retrieve error details:\n{error_details}")
            return f"Error retrieving from RAG: {e}"

    def _run_reasoning_loop(self, query: str, context: str = "") -> str:
        """Execute the sequential RAG agent with reasoning loop."""
        start_time = time.time()
        print(f"🔄 [DEBUG] SequentialRAGAgent._run_reasoning_loop() called")
        print(f"🔄 [Sequential RAG Agent] Starting iterative search for: {query[:50]}...")

        # Reset state for fresh run
        self.calls_made = 0
        self.retrieved_chunks = []
        self.retrieved_contexts = []
        self.retrieved_metadata = []
        self.total_chunks_retrieved = 0
        self.duplicates_removed = 0
        self.reasoning_steps = []

        # Build initial prompt
        system_prompt = self._create_prompt_template()
        
        # Prepare conversation history
        messages = [
            {"role": "system", "content": system_prompt}
        ]

        # Add context if provided
        agent_input = query
        if context.strip():
            agent_input = f"Context from previous retrieval:\n{context}\n\nQuestion: {query}"

        messages.append({"role": "user", "content": agent_input})

        all_retrieved_contexts = []
        iteration = 0

        try:
            while iteration < self.max_calls:
                iteration += 1
                print(f"🔄 [DEBUG] SequentialRAGAgent._run_reasoning_loop() - Iteration {iteration}/{self.max_calls}")
                
                # Get agent's reasoning and next action
                print(f"🤖 [DEBUG] SequentialRAGAgent - Calling Groq API for reasoning (iteration {iteration})")
                response = self.groq_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.3,
                    max_tokens=1000
                )

                agent_response = response.choices[0].message.content.strip()
                print(f"📝 [DEBUG] SequentialRAGAgent - Got agent response (length: {len(agent_response)})")
                
                # Check if agent wants to search
                if "SEARCH:" in agent_response:
                    print(f"🔍 [DEBUG] SequentialRAGAgent - Agent requested SEARCH action")
                    # Extract search query
                    search_query = agent_response.split("SEARCH:")[-1].strip()
                    if not search_query:
                        # Try to extract from reasoning
                        lines = agent_response.split("\n")
                        for line in lines:
                            if line.strip() and not line.strip().startswith("SEARCH:"):
                                search_query = line.strip()
                                break
                    
                    # Store reasoning step
                    self.reasoning_steps.append({
                        "step": f"Iteration {iteration}",
                        "reasoning": agent_response,
                        "action": "SEARCH",
                        "query": search_query
                    })

                    # Retrieve information
                    retrieved_context = self._retrieve(search_query)
                    all_retrieved_contexts.append(retrieved_context)

                    # Add to conversation
                    messages.append({"role": "assistant", "content": agent_response})
                    messages.append({
                        "role": "user",
                        "content": f"Retrieved information:\n{retrieved_context}\n\nContinue your search strategy. Make another SEARCH call if needed, or provide FINAL_ANSWER if you have enough information."
                    })

                elif "FINAL_ANSWER:" in agent_response:
                    # Agent is done
                    print(f"✅ [DEBUG] SequentialRAGAgent - Agent provided FINAL_ANSWER")
                    final_answer = agent_response.split("FINAL_ANSWER:")[-1].strip()
                    
                    self.reasoning_steps.append({
                        "step": f"Final Answer",
                        "reasoning": agent_response,
                        "action": "FINAL_ANSWER"
                    })

                    # Format response with both agent's answer and raw contexts
                    response_parts = [
                        f"Sequential RAG Agent - Retrieved {len(self.retrieved_contexts)} contexts from {self.calls_made} searches:",
                        "",
                        "=== RAG Agent's Analysis ===",
                        final_answer.strip(),
                        "",
                        "=== Raw Contexts Retrieved ===",
                        "",
                    ]

                    # Add all retrieved contexts separated by markers
                    for i, context in enumerate(self.retrieved_contexts, 1):
                        response_parts.extend([
                            f"=== RAG Context {i} ===",
                            context.strip(),
                            "",
                        ])

                    # Add debug info about search iterations
                    response_parts.extend([
                        f"({self.calls_made} RAG searches performed)",
                    ])

                    execution_time = time.time() - start_time
                    print(
                        f"✅ [Sequential RAG Agent] Completed in {execution_time:.2f}s with {self.calls_made} RAG calls"
                    )
                    print(
                        f"📄 [Sequential RAG Agent] Retrieved {len(self.retrieved_contexts)} contexts"
                    )

                    return "\n".join(response_parts)

                else:
                    # Agent is reasoning, continue the loop
                    print(f"💭 [DEBUG] SequentialRAGAgent - Agent is reasoning (no SEARCH or FINAL_ANSWER detected)")
                    self.reasoning_steps.append({
                        "step": f"Iteration {iteration}",
                        "reasoning": agent_response,
                        "action": "REASONING"
                    })

                    messages.append({"role": "assistant", "content": agent_response})
                    messages.append({
                        "role": "user",
                        "content": "Please make a SEARCH call to retrieve information, or provide FINAL_ANSWER if you have enough information."
                    })

            # Max iterations reached
            final_answer = "Maximum iterations reached. Here's what I found:\n\n" + "\n\n".join(all_retrieved_contexts[:3])
            
            response_parts = [
                f"Sequential RAG Agent - Retrieved {len(self.retrieved_contexts)} contexts from {self.calls_made} searches:",
                "",
                "=== RAG Agent's Analysis ===",
                final_answer,
                "",
                "=== Raw Contexts Retrieved ===",
                "",
            ]

            for i, context in enumerate(self.retrieved_contexts, 1):
                response_parts.extend([
                    f"=== RAG Context {i} ===",
                    context.strip(),
                    "",
                ])

            execution_time = time.time() - start_time
            print(
                f"✅ [Sequential RAG Agent] Completed in {execution_time:.2f}s with {self.calls_made} RAG calls (max reached)"
            )

            return "\n".join(response_parts)

        except Exception as e:
            execution_time = time.time() - start_time
            print(
                f"❌ [Sequential RAG Agent] Failed after {execution_time:.2f}s: {e}"
            )
            import traceback
            traceback.print_exc()
            return f"Sequential RAG Agent encountered an error: {e!s}"

    def run(self, query: str, context: str = "") -> str:
        """Execute the sequential RAG agent."""
        print(f"🚀 [DEBUG] SequentialRAGAgent.run() called with query: {query[:50]}...")
        print(f"🔍 [DEBUG] SequentialRAGAgent.run() - Starting execution")
        result = self._run_reasoning_loop(query, context)
        print(f"✅ [DEBUG] SequentialRAGAgent.run() - Execution completed")
        return result

    def reset(self) -> None:
        """Reset the agent state."""
        self.calls_made = 0
        self.retrieved_chunks = []
        self.retrieved_contexts = []
        self.retrieved_metadata = []
        self.total_chunks_retrieved = 0
        self.duplicates_removed = 0
        self.reasoning_steps = []

    @property
    def chunks(self) -> List[Dict[str, Any]]:
        """Get retrieved chunks from all RAG calls."""
        return self.retrieved_chunks.copy()

    @property
    def contexts(self) -> List[str]:
        """Get retrieved contexts from all RAG calls."""
        return self.retrieved_contexts.copy()

    @property
    def metadata(self) -> List[Dict[str, Any]]:
        """Get retrieved metadata from all RAG calls."""
        return self.retrieved_metadata.copy()


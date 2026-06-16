# ruff: noqa: FBT001, FBT002

"""
Sequential AccGPT Agent - ReAct-style sequential retrieval agent.

This module implements a ReAct-style agent that makes sequential AccGPT calls,
rephrasing queries based on previous results until it finds a satisfactory answer.
Similar to the MCP agent pattern but specialized for AccGPT retrieval.
"""

import time
from typing import Any

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.memory import ConversationBufferMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from accgpt_v2.accgpt import ACCGPT
from accgpt_v2.user import User


class SequentialAccGPTInput(BaseModel):
    """Input for Sequential AccGPT agent."""

    query: str = Field(
        description="The original query that requires sequential AccGPT retrieval with query rephrasing based on previous results."
    )
    context: str = Field(
        default="", description="Optional context from previous retrieval steps"
    )


class SequentialAccGPTAgent:
    """A ReAct-style agent that makes sequential AccGPT calls with query rephrasing.

    This agent:
    - Makes at least 1 AccGPT call, up to 3 maximum
    - Rephrases queries based on previous results using ReAct pattern
    - Uses LangChain AgentExecutor with memory for sequential calls
    - Stops when it has found a satisfactory answer or reached max calls
    """

    def __init__(
        self,
        accgpt: ACCGPT,
        config: dict[str, Any],
        user: User,
        max_calls: int = 5,
        stream_callback: Any = None,
    ) -> None:
        """Initialize the sequential AccGPT agent.

        Args:
            accgpt: AccGPT instance for retrieval
            config: AccGPT configuration dictionary
            user: User object for context
            max_calls: Maximum number of AccGPT calls (default 3)
        """
        self.accgpt = accgpt
        self.config = config
        self.user = user
        self.max_calls = max_calls
        self.stream_callback = stream_callback
        self.calls_made = 0
        self.retrieved_urls: list[str] = []
        self.retrieved_contexts: list[str] = []
        self.retrieved_url_chunks: set[tuple[str, float]] = (
            set()
        )  # Track (url, chunk_nb) pairs to avoid duplicates
        self.total_docs_retrieved = 0
        self.duplicates_removed = 0

        # Initialize LLM with same configuration as other agents
        print(
            f"🔍 [DEBUG] Initializing LLM with model: {config['agentic_rag']['agentic_groq_model']}"
        )
        try:
            # Using ChatOpenAI for full control over base_url (works with LiteLLM proxy)
            self.llm = ChatOpenAI(
                api_key=config["api"]["groq_api"]["api_key"],
                base_url=config["api"]["groq_api"]["base_url"],
                model=config["agentic_rag"]["agentic_groq_model"],
                temperature=config["llm"]["generate_params"]["temperature"],
                max_tokens=config["llm"]["generate_params"]["max_new_tokens"],
                model_kwargs={
                    "tool_choice": "auto",
                    "parallel_tool_calls": False,  # Sequential for ReAct pattern
                },
            )
        except Exception as e:
            print(f"❌ [DEBUG] LLM initialization failed: {type(e).__name__}: {e}")
            raise
        else:
            print("✅ [DEBUG] LLM initialized successfully")

        # Initialize memory for the agent
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            input_key="input",
            output_key="output",
        )

        # Create AccGPT tool for the agent
        self.accgpt_tools = [self._create_accgpt_tool()]

        # Create agent executor
        self.agent_executor = self._initialize_agent()

        # Create the main LangChain tool
        self.tool = self._create_langchain_tool()

    def _create_accgpt_tool(self) -> Any:
        """Create AccGPT tool for internal agent use."""

        @tool("retrieve", return_direct=False)
        def retrieve(query: str) -> str:
            """Retrieve information from CERN documents using AccGPT.

            Args:
                query: The search query for CERN documentation

            Returns:
                Retrieved information from CERN documents
            """
            try:
                # Send streaming update
                if self.stream_callback:
                    self.stream_callback(
                        {
                            "type": "accgpt_call",
                            "message": f"   📚 AccGPT Call #{self.calls_made + 1}: {query[:50]}{'...' if len(query) > 50 else ''}",  # noqa: PLR2004
                            "stage": "accgpt_retrieval",
                            "query": query,
                        }
                    )

                # Call AccGPT retrieve (not predict - we just want context)
                result = self.accgpt.retrieve(self.user, query)

                # Print embedding model
                print(
                    f"🔍 [DEBUG] AccGPT embedding model: {self.accgpt.RAG_handler.emb_model}"
                )

                # Extract URLs and context for later use with duplicate checking
                if "urls" in result and "chunk_nbs" in result:
                    new_urls = result["urls"]
                    new_chunk_nbs = result.get("chunk_nbs", [])

                    # Track total docs retrieved across all calls
                    self.total_docs_retrieved += len(new_urls)

                    # Only add URL-chunk pairs that we haven't seen before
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

                if "context" in result:
                    # Split the aggregated context back into individual document contexts
                    # AccGPT uses "\n\n-\n\n" as separator between document contexts
                    full_context = result["context"]
                    individual_contexts = full_context.split("\n\n-\n\n")

                    # Add all individual contexts from this call
                    # (duplicate filtering happens at URL level above, contexts should match)
                    for context in individual_contexts:
                        if context.strip():  # Only add non-empty contexts
                            self.retrieved_contexts.append(context.strip())

                self.calls_made += 1

                # Return the full context
                return result.get("context", "No context retrieved")

            except Exception as e:
                return f"Error retrieving from AccGPT: {e}"

        retrieve.description = "Retrieve information from CERN documents using AccGPT. Use this tool to search for CERN-related information."

        return retrieve

    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Create ReAct-style prompt template for sequential AccGPT calls."""

        # Get current date context for temporal queries
        try:
            from accgpt_v2.llm import extract_llm_header

            database = self.config["path"]["emb_data_path"]
            date_header = extract_llm_header(database, system_type="agentic")
        except Exception as e:
            print(f"⚠️ Could not get date context for AccGPT agent: {e}")
            date_header = "Current date information not available."

        system_prompt = f"""{date_header}

You are an expert CERN information retrieval agent that performs strategic, multi-step searches to gather comprehensive information using advanced search methodology.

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
   - Use synonyms and alternative terminology (e.g., "accelerator" vs "collider" vs "beamline")
   - Try different perspectives (user guide vs technical specs vs troubleshooting)
   - Include CERN-specific abbreviations and project names
   - Search for documentation types (procedures, manuals, reports, presentations)
   - Consider temporal aspects (current vs historical vs planned)

5. SEARCH PATTERNS TO APPLY:
   - Broad → Specific: Start general, then drill down into details
   - Multi-angle: Same topic from different viewpoints (operation, maintenance, design)
   - Cross-reference: Search for related systems/components that interact
   - Validation: Search for examples, case studies, or practical applications
   - Gap-filling: Target specific missing pieces identified from previous searches

ENHANCED STOPPING CRITERIA:
- Comprehensive coverage: All major aspects of the query have been addressed
- Diminishing returns: Recent searches aren't adding significantly new information
- Cross-validation: Multiple sources confirm the same information
- Depth achieved: Both high-level overview AND specific details obtained
- Question resolution: Original question and follow-up questions are answerable
- Maximum attempts reached: {self.max_calls} searches completed

QUERY REFINEMENT STRATEGIES:
- TOO GENERAL → Add specific constraints, timeframes, or system names
- TOO NARROW → Broaden scope or try alternative approaches
- WRONG FOCUS → Clarify context, add disambiguating terms
- INCOMPLETE → Target specific gaps, ask follow-up sub-questions
- TECHNICAL GAPS → Search for procedures, examples, troubleshooting guides
- CONTEXT MISSING → Look for background, prerequisites, related systems

ADVANCED SEARCH TACTICS:
- Use CERN project names/codes when relevant (LHC, ATLAS, CMS, ALICE, LHCb, etc.)
- Include both formal and informal terminology
- Search for different document types (manuals, procedures, reports, presentations)
- Consider operational vs design vs maintenance perspectives
- Look for version/update information when dealing with evolving systems

IMPORTANT RULES:
- ALWAYS make at least 1 AccGPT search call using the accgpt_retrieve tool
- Make up to {self.max_calls} strategic calls maximum
- Each query should build on previous results with clear rationale
- Explicitly state your search strategy and reasoning for each step
- Provide comprehensive analysis integrating all retrieved information
- Your analysis serves as expert synthesis alongside raw contexts

Available tool: accgpt_retrieve - Use this to strategically search CERN documentation
"""

        return ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder("agent_scratchpad"),
            ]
        )

    def _initialize_agent(self) -> AgentExecutor:
        """Initialize the ReAct agent executor."""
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
                max_iterations=10,  # Same as working MCP agent
                early_stopping_method="generate",
                handle_parsing_errors="The previous AccGPT tool call failed. Continue with your task using available information. If you have enough information to answer the user's question, provide your response now. Otherwise, try a different approach.",
                verbose=False,
                return_intermediate_steps=True,
                max_execution_time=60,  # Same as working MCP agent
            )

        except Exception as e:
            print(f"⚠️ Failed to initialize Sequential AccGPT agent: {e}")
            raise

    def _create_langchain_tool(self) -> Any:
        """Create the main LangChain tool for this agent."""

        @tool(
            "sequential_accgpt_agent",
            args_schema=SequentialAccGPTInput,
            return_direct=False,
        )
        def sequential_accgpt_tool(query: str, context: str = "") -> str:
            return self._run(query, context)

        sequential_accgpt_tool.description = """Sequential AccGPT Agent - Makes iterative AccGPT calls with query rephrasing.

This agent performs ReAct-style sequential retrieval:
- Makes 1-3 AccGPT calls with query refinement based on previous results
- Rephrases queries to fill gaps or explore different angles
- Stops when finding comprehensive information or reaching max calls
- Ideal for complex queries requiring iterative search refinement

Use when you need thorough AccGPT retrieval with intelligent query adaptation."""

        return sequential_accgpt_tool

    def _run(self, query: str, context: str = "") -> str:
        """Execute the sequential AccGPT agent."""
        start_time = time.time()
        print(
            f"🔄 [Sequential AccGPT Agent] Starting iterative search for: {query[:50]}..."
        )

        # Reset state for fresh run
        self.calls_made = 0
        self.retrieved_urls = []
        self.retrieved_contexts = []
        self.retrieved_url_chunks = set()
        self.total_docs_retrieved = 0
        self.duplicates_removed = 0
        self.memory.clear()

        # Populate memory with User's chat history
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
            # Prepare input with context if provided
            agent_input = query
            if context.strip():
                agent_input = (
                    f"Context from previous retrieval:\n{context}\n\nQuestion: {query}"
                )

            print(
                f"🔍 [DEBUG] About to execute agent with input: {agent_input[:100]}..."
            )

            # Execute the agent with debugging
            try:
                result = self.agent_executor.invoke({"input": agent_input})
                print(
                    f"✅ [DEBUG] Agent execution successful, result keys: {result.keys()}"
                )
            except Exception as agent_error:
                print(
                    f"❌ [DEBUG] Agent execution failed: {type(agent_error).__name__}: {agent_error}"
                )

                # Try to debug the LLM directly
                print("🔍 [DEBUG] Testing LLM directly...")
                try:
                    test_response = self.llm.invoke(
                        [{"role": "user", "content": "Test message"}]
                    )
                    print(
                        f"✅ [DEBUG] Direct LLM test successful, response type: {type(test_response)}"
                    )
                    print(
                        f"✅ [DEBUG] Response content preview: {str(test_response)[:200]}..."
                    )
                    print(f"✅ [DEBUG] Response attributes: {dir(test_response)}")
                except Exception as llm_error:
                    print(
                        f"❌ [DEBUG] Direct LLM test failed: {type(llm_error).__name__}: {llm_error}"
                    )

                # Try to debug with tools
                print("🔍 [DEBUG] Testing LLM with tools...")
                try:
                    llm_with_tools = self.llm.bind_tools(self.accgpt_tools)
                    tool_response = llm_with_tools.invoke(
                        [{"role": "user", "content": "Search for CERN information"}]
                    )
                    print(
                        f"✅ [DEBUG] LLM with tools test successful, response type: {type(tool_response)}"
                    )
                    print(
                        f"✅ [DEBUG] Tool response content: {str(tool_response)[:200]}..."
                    )
                except Exception as tool_error:
                    print(
                        f"❌ [DEBUG] LLM with tools test failed: {type(tool_error).__name__}: {tool_error}"
                    )

                raise agent_error  # noqa: TRY201
            final_answer = result["output"]
            intermediate_steps = result.get("intermediate_steps", [])

            # Debug: Print all tool calls made by the agent
            print("🔍 [DEBUG] Sequential AccGPT Agent - Tool call summary:")
            print(f"   Total agent steps: {len(intermediate_steps)}")
            print(f"   AccGPT calls made: {self.calls_made}")

            for i, (action, observation) in enumerate(intermediate_steps, 1):
                tool_name = getattr(action, "tool", "unknown")
                tool_input = getattr(action, "tool_input", {})
                print(f"   Step {i}: {tool_name}")
                print(f"     Input: {tool_input}")
                print(f"     Output length: {len(str(observation))} chars")
                print(f"     Output preview: {str(observation)[:50]}...")

            # Format response with both agent's answer and raw contexts
            response_parts = [
                f"Sequential AccGPT Agent - Retrieved {len(self.retrieved_contexts)} contexts from {self.calls_made} searches:",
                "",
                "=== AccGPT Agent's Analysis ===",
                final_answer.strip(),
                "",
                "=== Raw Contexts Retrieved ===",
                "",
            ]

            # Add all retrieved contexts separated by markers
            for i, context in enumerate(self.retrieved_contexts, 1):
                response_parts.extend(
                    [
                        f"=== AccGPT Context {i} ===",
                        context.strip(),
                        "",
                    ]
                )

            # Add debug info about search iterations
            if intermediate_steps:
                response_parts.extend(
                    [
                        f"({self.calls_made} AccGPT searches performed across {len(intermediate_steps)} agent steps)",
                    ]
                )

            execution_time = time.time() - start_time
            print(
                f"✅ [Sequential AccGPT Agent] Completed in {execution_time:.2f}s with {self.calls_made} AccGPT calls"
            )
            print(
                f"📄 [Sequential AccGPT Agent] Retrieved {len(self.retrieved_contexts)} contexts from {len(self.retrieved_urls)} unique documents"
            )

            return "\n".join(response_parts)

        except Exception as e:
            execution_time = time.time() - start_time
            print(
                f"❌ [Sequential AccGPT Agent] Failed after {execution_time:.2f}s: {e}"
            )
            return f"Sequential AccGPT Agent encountered an error: {e!s}"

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
        """Get retrieved URLs from all AccGPT calls."""
        return self.retrieved_urls.copy()

    @property
    def contexts(self) -> list[str]:
        """Get retrieved contexts from all AccGPT calls."""
        return self.retrieved_contexts.copy()

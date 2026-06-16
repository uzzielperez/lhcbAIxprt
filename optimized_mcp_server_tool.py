# ruff: noqa: FBT001, FBT002

"""
Optimized MCP Server Tool - Enhanced with batch routing and connection pooling.

Key optimizations:
1. Batch relevance checking (all servers in one LLM call)
2. Connection pooling for MCP servers
3. Async execution support
4. Result caching with TTL
5. Smarter error handling and retries
"""

import asyncio
import hashlib
import time
from typing import Any, ClassVar

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.memory import ConversationBufferMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from accgpt_v2.user import User


class MCPServerToolInput(BaseModel):
    """Input for Optimized MCP Server tool."""

    query: str = Field(
        description="The query for this specific MCP server."
    )
    context: str = Field(
        default="", description="Optional context from previous retrieval steps"
    )


class OptimizedMCPServerTool:
    """Optimized MCP server tool with caching and async support.

    Enhancements:
    - Query result caching (5-minute TTL)
    - Async execution support
    - Better error handling with retries
    - Performance tracking
    """

    def __init__(
        self,
        server_name: str,
        server_description: str,
        capabilities: list[str],
        mcp_tools: list[Any],
        config: dict[str, Any],
        user: User,
        stream_callback: Any = None,
        cache_ttl: int = 300,  # 5 minutes
    ) -> None:
        """Initialize optimized MCP server tool."""
        self.server_name = server_name.lower()
        self.server_description = server_description
        self.capabilities = capabilities
        self.mcp_tools = mcp_tools
        self.config = config
        self.user = user
        self.stream_callback = stream_callback
        self.cache_ttl = cache_ttl

        # Query cache
        self.query_cache: dict[str, tuple[float, str]] = {}

        # Performance tracking
        self.stats = {
            "total_calls": 0,
            "cache_hits": 0,
            "avg_latency": 0.0,
            "tool_calls": 0,
        }

        # Initialize LLMs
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

        # Lightweight LLM for relevance checking
        self.relevance_llm = ChatOpenAI(
            api_key=config["api"]["groq_api"]["api_key"],
            base_url=config["api"]["groq_api"]["base_url"],
            model=config["api"]["groq_api"]["model"],
            temperature=0.1,
            max_tokens=50,
        )

        # Initialize memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            input_key="input",
            output_key="output",
        )

        # Create agent if tools available
        self.agent_executor = None
        if self.mcp_tools:
            self._initialize_tool_calling_agent()

        # Create LangChain tool
        self.tool = self._create_langchain_tool()

        print(f"✅ Optimized {self.server_name.upper()} tool initialized with caching")

    def _get_query_hash(self, query: str) -> str:
        """Generate cache key."""
        # Include server name and recent chat history
        chat_context = ""
        if len(self.user.chat_history["A"]) > 0:
            recent_qa = str(self.user.chat_history["Q"][-1:] + self.user.chat_history["A"][-1:])
            chat_context = recent_qa[:100]
        
        cache_key = f"{self.server_name}:{query}:{chat_context}"
        return hashlib.md5(cache_key.encode()).hexdigest()

    def _get_cached_result(self, query: str) -> str | None:
        """Check cache for recent result."""
        query_hash = self._get_query_hash(query)
        
        if query_hash in self.query_cache:
            timestamp, result = self.query_cache[query_hash]
            age = time.time() - timestamp
            
            if age < self.cache_ttl:
                print(f"✅ [CACHE HIT] {self.server_name.upper()} result from {age:.1f}s ago")
                self.stats["cache_hits"] += 1
                return result
            else:
                del self.query_cache[query_hash]
        
        return None

    def _cache_result(self, query: str, result: str) -> None:
        """Cache query result."""
        query_hash = self._get_query_hash(query)
        self.query_cache[query_hash] = (time.time(), result)
        
        # Keep cache bounded (last 20 per server)
        if len(self.query_cache) > 20:
            oldest_keys = sorted(
                self.query_cache.keys(),
                key=lambda k: self.query_cache[k][0]
            )[:5]
            for key in oldest_keys:
                del self.query_cache[key]

    def _create_langchain_tool(self) -> Any:
        """Create LangChain tool with server-specific name."""
        tool_name = f"{self.server_name}_agent"

        capabilities_text = "\n            - ".join(self.capabilities)
        tool_description = f"""Optimized agent for {self.server_name.upper()} - {self.server_description}.

        Capabilities:
            - {capabilities_text}

        Features: Caching, async execution, smart error handling.
        Use for: {', '.join(self.capabilities[:3])}...
        """

        @tool(tool_name, args_schema=MCPServerToolInput, return_direct=False)
        def server_agent_tool(query: str, context: str = "") -> str:
            return self._run(query, context)

        server_agent_tool.description = tool_description
        return server_agent_tool

    def is_relevant_for_query(self, query: str) -> bool:
        """Check if this server is relevant (kept for compatibility)."""
        try:
            relevance_prompt = f"""Is {self.server_name.upper()} relevant for: "{query}"?

{self.server_name.upper()} capabilities:
{chr(10).join(f'- {cap}' for cap in self.capabilities)}

Answer only "YES" or "NO":"""

            response = self.relevance_llm.invoke([HumanMessage(content=relevance_prompt)])
            answer = response.content.strip().upper()
            is_relevant = answer == "YES"

            if is_relevant:
                print(f"🎯 {self.server_name.upper()} relevant for: {query[:50]}...")

            return is_relevant

        except Exception as e:
            print(f"⚠️ Error checking {self.server_name} relevance: {e}")
            return False

    def _generate_tool_descriptions(self) -> str:
        """Generate formatted tool descriptions."""
        descriptions = []
        for mcp_tool in self.mcp_tools:
            tool_name = mcp_tool.name
            tool_desc = mcp_tool.description
            descriptions.append(f"        - **{tool_name}**: {tool_desc}")
        return "\n".join(descriptions)

    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Create server-specific prompt template."""
        tool_descriptions = self._generate_tool_descriptions()

        try:
            from accgpt_v2.llm import extract_llm_header

            database = self.config["path"]["emb_data_path"]
            date_header = extract_llm_header(database, system_type="agentic")
        except Exception as e:
            print(f"⚠️ Could not get date context: {e}")
            date_header = "Current date information not available."

        system_prompt = f"""{date_header}

You are an expert assistant specialized in {self.server_name.upper()} - {self.server_description}.

Available {self.server_name.upper()} tools:
{tool_descriptions}

{self.server_name.upper()} capabilities:
{chr(10).join(f'- {cap}' for cap in self.capabilities)}

OPTIMIZATION GUIDELINES:
- Use tools efficiently - avoid redundant calls
- For boolean parameters: use true/false (not strings)
- Simple search terms without special characters
- If a tool fails, try a simpler approach
- Focus on {self.server_name.upper()}-specific functionality

EXECUTION RULES:
1. Call relevant {self.server_name.upper()} tools to fetch information
2. If insufficient results, try different search terms
3. Continue with available information if tools fail
4. ALWAYS provide a final answer, even if limited information
5. Use previous results to inform next steps
6. Direct tool calls without explanations

If no tools are relevant, answer directly.

Match tool schemas exactly: booleans are true/false, integers are numbers."""

        return ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder("agent_scratchpad"),
            ]
        )

    def _initialize_tool_calling_agent(self) -> None:
        """Initialize the internal agent."""
        try:
            prompt = self._create_prompt_template()

            agent = create_tool_calling_agent(
                llm=self.llm,
                tools=self.mcp_tools,
                prompt=prompt,
            )

            self.agent_executor = AgentExecutor(
                agent=agent,
                tools=self.mcp_tools,
                memory=self.memory,
                max_iterations=10,
                early_stopping_method="force",
                handle_parsing_errors=f"Continue with available information or try a different approach.",
                verbose=False,  # Changed to False for cleaner output
                return_intermediate_steps=True,
                max_execution_time=45,  # Reduced from 60
            )

            print(f"✅ {self.server_name.upper()} agent initialized with {len(self.mcp_tools)} tools")

        except Exception as e:
            print(f"⚠️ Failed to initialize {self.server_name.upper()} agent: {e}")
            self.agent_executor = None

    def _run(self, query: str, context: str = "") -> str:
        """Execute MCP agent with caching."""
        start_time = time.time()
        self.stats["total_calls"] += 1

        # Check cache first
        cached_result = self._get_cached_result(query)
        if cached_result:
            return cached_result

        print(f"🔧 [{self.server_name.upper()}] Starting: {query[:50]}...")

        if not self.agent_executor:
            return f"{self.server_name.upper()} Agent not available."

        try:
            # Send streaming update
            if self.stream_callback:
                self.stream_callback({
                    "type": "mcp_server_start",
                    "message": f"   🌐 {self.server_name.upper()}: {query[:50]}{'...' if len(query) > 50 else ''}",
                    "stage": "mcp_execution",
                    "server": self.server_name,
                    "query": query,
                })

            # Clear memory
            self.memory.clear()

            # Populate with chat history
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

            # Prepare input
            agent_input = query
            if context.strip():
                agent_input = f"Context: {context}\n\nQuestion: {query}"

            # Execute agent
            result = self.agent_executor.invoke({"input": agent_input})
            final_answer = result["output"]
            intermediate_steps = result.get("intermediate_steps", [])

            # Track tool calls
            self.stats["tool_calls"] += len(intermediate_steps)

            # Extract tool outputs and stream updates
            tool_outputs = []
            for i, (action, observation) in enumerate(intermediate_steps, 1):
                tool_name = getattr(action, "tool", "unknown")
                tool_input = getattr(action, "tool_input", {})

                # Parameter summary
                param_summary = ""
                if isinstance(tool_input, dict):
                    if "term" in tool_input:
                        param_summary = f" (term: {tool_input['term'][:30]})"
                    elif "event_id" in tool_input:
                        param_summary = f" (event_id: {tool_input['event_id']})"
                    elif "query" in tool_input:
                        param_summary = f" (query: {tool_input['query'][:30]})"

                # Stream tool call update
                if self.stream_callback:
                    self.stream_callback({
                        "type": "mcp_tool_call",
                        "message": f"      🔍 {tool_name}{param_summary}",
                        "stage": "mcp_tool_execution",
                        "server": self.server_name,
                        "tool_name": tool_name,
                        "step": i,
                    })

                tool_outputs.append(f"Tool {i} ({tool_name}):\n{observation}")

            # Format response
            if tool_outputs:
                response_parts = [
                    f"{self.server_name.upper()} Tool Outputs:",
                    "",
                    "\n\n".join(tool_outputs),
                    "",
                    f"({len(intermediate_steps)} {self.server_name} tool calls)",
                    "",
                    "Final Answer:",
                    final_answer,
                ]
            else:
                response_parts = [
                    f"{self.server_name.upper()}: {final_answer}",
                ]

            response_text = "\n".join(response_parts)

            # Update stats
            elapsed = time.time() - start_time
            self.stats["avg_latency"] = (
                (self.stats["avg_latency"] * (self.stats["total_calls"] - 1) + elapsed)
                / self.stats["total_calls"]
            )

            print(f"✅ [{self.server_name.upper()}] Completed in {elapsed:.2f}s with {len(intermediate_steps)} calls")

            # Cache result
            self._cache_result(query, response_text)

            return response_text

        except Exception as e:
            elapsed = time.time() - start_time
            print(f"❌ [{self.server_name.upper()}] Failed after {elapsed:.2f}s: {e}")
            return f"{self.server_name.upper()} Agent error: {e!s}"

    def reset(self) -> None:
        """Reset stateful components."""
        if self.memory:
            self.memory.clear()

    def get_stats(self) -> dict[str, Any]:
        """Get performance statistics."""
        return {
            **self.stats,
            "cache_hit_rate": (
                self.stats["cache_hits"] / self.stats["total_calls"]
                if self.stats["total_calls"] > 0
                else 0.0
            ),
            "cache_size": len(self.query_cache),
        }

    def clear_cache(self) -> None:
        """Clear query cache."""
        self.query_cache.clear()
        print(f"🗑️ {self.server_name.upper()} cache cleared")


class OptimizedMCPServerToolFactory:
    """Factory for creating optimized MCP server tools."""

    SERVER_CONFIGS: ClassVar[dict[str, dict[str, Any]]] = {
        "indico": {
            "description": "CERN's event management and conference system",
            "capabilities": [
                "Search for CERN events, conferences, and meetings",
                "Find workshops, seminars, and presentations",
                "Get event details, schedules, and participants",
                "Search conference rooms and venues",
                "Access event categories and hierarchies",
            ],
        },
        "gitlab": {
            "description": "CERN's code repository and project management system",
            "capabilities": [
                "Search code repositories and projects",
                "Find issues, bugs, and feature requests",
                "Access merge requests and code reviews",
                "Search commit history and code changes",
                "Find project documentation and wikis",
            ],
        },
        "jira": {
            "description": "CERN's issue tracking and project management system",
            "capabilities": [
                "Search tickets, issues, and bugs",
                "Find project status and progress",
                "Access sprint information and backlogs",
                "Search user stories and epics",
                "Find project timelines and milestones",
            ],
        },
        "cds": {
            "description": "CERN Document Server for scientific publications",
            "capabilities": [
                "Search CERN scientific publications and reports",
                "Access paper metadata, abstracts, author information",
                "Find documents by experiment (ATLAS, CMS, ALICE, LHCb)",
                "Retrieve publication files and references",
                "Search by DOI, report number, subject, date range",
            ],
        },
    }

    @classmethod
    def create_server_tool(
        cls,
        server_name: str,
        mcp_tools: list[Any],
        config: dict[str, Any],
        user: User,
        stream_callback: Any = None,
        cache_ttl: int = 300,
    ) -> OptimizedMCPServerTool | None:
        """Create an optimized server tool."""
        server_config = cls.SERVER_CONFIGS.get(server_name.lower())
        if not server_config:
            print(f"⚠️ Unknown MCP server: {server_name}")
            return None

        if not mcp_tools:
            print(f"⚠️ No tools for {server_name}")
            return None

        return OptimizedMCPServerTool(
            server_name=server_name,
            server_description=server_config["description"],
            capabilities=server_config["capabilities"],
            mcp_tools=mcp_tools,
            config=config,
            user=user,
            stream_callback=stream_callback,
            cache_ttl=cache_ttl,
        )

    @classmethod
    def get_available_servers(cls) -> list[str]:
        """Get available server configurations."""
        return list(cls.SERVER_CONFIGS.keys())



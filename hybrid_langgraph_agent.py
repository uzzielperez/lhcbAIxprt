# ruff: noqa: FBT001, FBT002

"""
Hybrid LangGraph Agent for Comprehensive Multi-Modal RAG
========================================================

This module implements a thorough agentic approach using LangGraph that ALWAYS
performs extensive retrieval from multiple sources to provide the most comprehensive
answers possible.

The agent's strategy:
- Always performs 3 carefully crafted AccGPT calls with different query angles
- Always performs a GraphRAG call for comprehensive graph-based retrieval
- Always checks MCP tools if potentially relevant
- Synthesizes all results into a comprehensive response

Author: Generated with Claude Code
"""

import asyncio
import json
import os
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Any, TypedDict

import numpy as np
import yaml
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

# Cross-encoder ranking only (no BM25 or sentence transformers needed)
from accgpt_v2.accgpt import ACCGPT
from accgpt_v2.agentic_rag_langchain.langchain_tools import (
    GraphRAGTool,
)
from accgpt_v2.agentic_rag_langchain.mcp_integration import MCPManager
from accgpt_v2.agentic_rag_langchain.mcp_server_tool import MCPServerToolFactory
from accgpt_v2.agentic_rag_langchain.sequential_accgpt_agent import (
    SequentialAccGPTAgent,
)
from accgpt_v2.graph_rag.ragtest.graphrag_search import GraphRAGSearch
from accgpt_v2.helpers import extract_llm_header
from accgpt_v2.user import User

MAX_QUERY_LENGTH = 200  # Maximum length for query reformulation
TOP_RANKED_URLS = 5  # Number of top URLs to return from reranking


# Removed MCPSourceConfig - no longer needed with single MCP agent


class AgentState(TypedDict):
    """State for the LangGraph agent."""

    messages: Sequence[BaseMessage]
    user: User
    query: str
    debug_info: list[str]
    tool_calls_made: list[dict[str, Any]]  # Add this to track tool calls
    urls: list[str]  # Add this to track URLs from tools
    contexts: list[str]  # Add this to track contexts from tools
    stream_callback: Callable[[dict], None] | None  # Add streaming callback
    enhanced_queries: dict[str, str]  # Add this to track enhanced queries
    routing_decisions: dict[str, bool]  # Add this to track routing decisions


class HybridLangGraphAgent:
    """
    Comprehensive LangGraph agent that performs thorough multi-modal retrieval.

    This agent ALWAYS:
    - Makes 3 AccGPT calls with different query formulations
    - Makes 1 GraphRAG call for comprehensive graph-based retrieval
    - Checks MCP tools for relevant information
    - Synthesizes everything into a comprehensive response
    """

    sequential_accgpt_agent: SequentialAccGPTAgent | None
    graphrag_tool: GraphRAGTool | None

    def __init__(
        self,
        accgpt_instance: ACCGPT | None = None,
        config_path: str = "./accgpt_v2/config.yaml",
        enable_graphrag: bool = True,
        enable_mcp: bool = True,
        mcp_servers: dict[str, Any] | None = None,
        verbose: bool = True,
        rerank_method: str = "response",  # "query", "response", or "combined"
        use_context_filtering: bool = True,  # When False: keep ALL contexts for synthesis, but still rank URLs
    ):
        """Initialize the comprehensive LangGraph agent."""
        self.config = self._load_config(config_path)

        # Read hybrid-specific config options
        agentic_config = self.config.get("agentic_rag", {})
        self.hybrid_enable_accgpt = agentic_config.get("hybrid_enable_accgpt", True)
        self.hybrid_enable_graphrag = agentic_config.get("hybrid_enable_graphrag", True)

        # Use hybrid-specific config for GraphRAG (ignore the parameter)
        self.enable_graphrag = self.hybrid_enable_graphrag
        self.enable_mcp = enable_mcp
        self.verbose = verbose
        self.rerank_method = agentic_config.get("rerank_method", rerank_method)
        self.use_context_filtering = agentic_config.get(
            "use_context_filtering", use_context_filtering
        )
        self.url_relevance_scores: dict[
            str, float
        ] = {}  # Store relevance scores from context filtering for ranking
        # Don't create a static user - use the one passed to predict()

        # Initialize core components
        self.accgpt = None
        if self.hybrid_enable_accgpt:
            if not accgpt_instance:
                self.accgpt = ACCGPT(self.config)
            else:
                self.accgpt = accgpt_instance
            print("✅ AccGPT initialized for hybrid mode")
        else:
            print("⚠️ AccGPT disabled in hybrid mode by configuration")

        # Initialize GraphRAG if enabled
        self.graphrag = None
        if enable_graphrag:
            try:
                self.graphrag = GraphRAGSearch(self.config)
                print("✅ GraphRAG initialized successfully")
            except Exception as e:
                print(f"⚠️  GraphRAG initialization failed: {e}")
                print(f"   Current working directory: {os.getcwd()}")
                print(
                    f"   Expected output directory: {self.config.get('graph_rag', {}).get('output_dir', 'Not set')}"
                )
                self.enable_graphrag = False

        # Initialize MCP manager if enabled
        self.mcp_manager = None
        if enable_mcp and mcp_servers:
            try:
                self.mcp_manager = MCPManager(mcp_servers)
                self._initialize_mcp_safely()
                print("✅ MCP servers initialized successfully")
            except Exception as e:
                print(f"⚠️  MCP initialization failed: {e}")
                self.enable_mcp = False

        # Initialize LLM for synthesis (no tools required)
        # Using ChatOpenAI for full control over base_url (works with LiteLLM proxy)
        self.llm = ChatOpenAI(
            api_key=self.config["api"]["groq_api"]["api_key"],
            base_url=self.config["api"]["groq_api"]["base_url"],
            model=self.config["agentic_rag"]["agentic_groq_model"],
            temperature=0.1,
        )

        self.final_answer_llm = ChatOpenAI(
            api_key=self.config["api"]["groq_api"]["api_key"],
            base_url=self.config["api"]["groq_api"]["base_url"],
            model=self.config["api"]["groq_api"]["model"],
            temperature=0.1,
        )

        # Initialize reformulation LLM (no thinking mode)
        self.reformulation_llm = ChatOpenAI(
            api_key=self.config["api"]["groq_api"]["api_key"],
            base_url=self.config["api"]["groq_api"]["base_url"],
            model=self.config["api"]["groq_api"][
                "model"
            ],  # Use a model without thinking mode
            temperature=0.1,
            max_tokens=MAX_QUERY_LENGTH,
        )

        # Initialize relevance checking LLM for routing decisions
        self.relevance_llm = ChatOpenAI(
            api_key=self.config["api"]["groq_api"]["api_key"],
            base_url=self.config["api"]["groq_api"]["base_url"],
            model=self.config["api"]["groq_api"][
                "model"
            ],  # Fast and efficient model for routing decisions
            temperature=0.1,
            max_tokens=200,  # Short response for routing JSON
            model_kwargs={
                "response_format": {"type": "json_object"},  # Force JSON response
            },
        )

        # Initialize context filtering LLM using fast Groq model
        self.context_filter_llm = ChatOpenAI(
            api_key=self.config["api"]["groq_api"]["api_key"],
            base_url=self.config["api"]["groq_api"]["base_url"],
            model=self.config["api"]["groq_api"][
                "model"
            ],  # Fast and efficient model for routing decisions
            temperature=0.0,
            max_tokens=50,  # Short response for relevance scoring
        )

        # Initialize LLM handler for chat history-based query rephrasing (GraphRAG needs this)
        self.llm_handler = None
        if self.enable_graphrag and self.hybrid_enable_graphrag:
            try:
                self.llm_handler = self.accgpt.LLM_handler  # type: ignore
                print(
                    "✅ [DEBUG] LLM handler initialized for GraphRAG query rephrasing"
                )
            except Exception as e:
                print(f"⚠️ [DEBUG] LLM handler initialization failed: {e}")
                print(
                    "⚠️ GraphRAG will use original query without chat history enhancement"
                )

        # URL ranking will use cross-encoder only (no BM25 or embedding fallback)

        # Initialize tools and store references for URL/context extraction
        self.tools = self._initialize_tools()
        self.tool_instances = self._get_tool_instances()

        # Bind tools to LLM with required tool choice for tool calling
        self.llm_with_tools = self.llm.bind_tools(
            self.tools,
            tool_choice="required",  # Force tool usage only when tools are bound
            parallel_tool_calls=True,
        )

        # Build the graph
        self.graph = self._build_graph()

        print(
            f"🚀 Comprehensive LangGraph Agent initialized with {len(self.tools)} tools"
        )

    def _load_config(self, config_path: str) -> dict[str, Any]:
        """Load configuration from YAML file."""
        with open(config_path) as f:
            return yaml.safe_load(f)

    def _initialize_mcp_safely(self) -> None:
        """Initialize MCP manager safely handling event loop issues."""
        if not self.mcp_manager:
            return

        try:
            # Check if there's already a running event loop
            try:
                asyncio.get_running_loop()
                # If we're in an existing loop, schedule the initialization as a task
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, self.mcp_manager.initialize())
                    future.result()
            except RuntimeError:
                # No running loop, create a new one
                asyncio.run(self.mcp_manager.initialize())
        except Exception as e:
            print(f"Error during MCP initialization: {e}")
            self.enable_mcp = False

    def _initialize_tools(self) -> list[BaseTool]:
        """Initialize all available tools."""
        tools = []

        # Create temporary user for tool initialization (used by multiple tools)
        temp_user = User(self.config, user_id=0)

        # Add Sequential AccGPT agent if AccGPT is enabled
        self.sequential_accgpt_agent = None
        if self.hybrid_enable_accgpt and self.accgpt:
            self.sequential_accgpt_agent = SequentialAccGPTAgent(
                accgpt=self.accgpt,
                config=self.config,
                user=temp_user,
                max_calls=5,
            )
            tools.append(self.sequential_accgpt_agent.tool)
            print(
                f"✅ Added Sequential AccGPT agent: {self.sequential_accgpt_agent.tool.name}"
            )
        else:
            print("⚠️ Sequential AccGPT agent not added (AccGPT disabled in config)")

        # Add GraphRAG tool if enabled
        self.graphrag_tool = None
        if self.enable_graphrag and self.graphrag:
            self.graphrag_tool = GraphRAGTool(self.graphrag, temp_user)
            tools.append(self.graphrag_tool.tool)
            print(f"✅ Added GraphRAG tool: {self.graphrag_tool.tool.name}")
        else:
            print(
                f"⚠️  GraphRAG tool not added: enable_graphrag={self.enable_graphrag}, graphrag={self.graphrag is not None}"
            )

        # Add MCP Server tools (one per server) if enabled
        self.mcp_server_tools = []
        if self.enable_mcp and self.mcp_manager:
            # Get tools grouped by server
            server_tools_map = self._group_mcp_tools_by_server()

            # Create individual server tools
            for server_name, server_tools in server_tools_map.items():
                server_tool = MCPServerToolFactory.create_server_tool(
                    server_name=server_name,
                    mcp_tools=server_tools,
                    config=self.config,
                    user=temp_user,
                    stream_callback=None,  # Will be updated in _update_user_context
                )

                if server_tool:
                    self.mcp_server_tools.append(server_tool)
                    tools.append(server_tool.tool)
                    print(
                        f"✅ Added {server_name.upper()} server tool with {len(server_tools)} tools"
                    )

            if self.mcp_server_tools:
                print(f"🔧 Total MCP servers enabled: {len(self.mcp_server_tools)}")
            else:
                print("⚠️ No MCP server tools could be created")

        if not self.mcp_server_tools:
            print("!!No MCP server tools available!!")

        print(f"🔧 Total tools initialized: {len(tools)}")
        for tool in tools:
            print(f"  - {tool.name}: {tool.description[:50]}...")

        return tools

    def _group_mcp_tools_by_server(self) -> dict[str, list[Any]]:
        """Group MCP tools by their server name based on tool name prefixes."""
        if not self.mcp_manager:
            return {}

        server_tools_map: dict[str, list[Any]] = {}
        all_mcp_tools = self.mcp_manager.get_tools()

        for tool in all_mcp_tools:
            # Skip configure tools - should be handled in UI
            if tool.name.lower() == "configure":
                continue

            # Extract server name from tool name prefix (e.g., "indico_search" -> "indico")
            tool_name = tool.name.lower()
            server_name = tool_name.split("_")[0] if "_" in tool_name else "unknown"

            if server_name not in server_tools_map:
                server_tools_map[server_name] = []

            server_tools_map[server_name].append(tool)

        # Debug info
        for server, tools in server_tools_map.items():
            tool_names = [t.name for t in tools]
            print(f"📋 {server.upper()}: {len(tools)} tools ({tool_names})")

        return server_tools_map

    def _get_tool_instances(self) -> dict[str, Any]:
        """Get references to tool instances for URL/context extraction."""
        instances = {}

        # Map tool names to their instances (only if they exist)
        if self.sequential_accgpt_agent:
            instances["sequential_accgpt_agent"] = self.sequential_accgpt_agent

        if self.graphrag_tool:
            instances["graphrag_search"] = self.graphrag_tool  # type: ignore

        # Map MCP server tools
        for server_tool in self.mcp_server_tools:
            instances[server_tool.tool.name] = server_tool  # type: ignore

        return instances

    def _route_tools(self, query: str, user: User) -> dict[str, bool]:
        """Central routing agent that selects which tools to call for the query."""
        # Build tool descriptions for routing decision
        tool_descriptions = []
        available_tool_keys = []

        # Add general retrieval option
        if self.hybrid_enable_accgpt or self.enable_graphrag:
            general_desc = "GENERAL_RETRIEVAL: AccGPT + GraphRAG for general CERN questions, document search, and broad knowledge retrieval"
            tool_descriptions.append(general_desc)
            available_tool_keys.append("general_retrieval")

        # Always add no_tools option for conversational queries
        no_tools_desc = "NO_TOOLS: Use when the query is conversational, personal, or doesn't require any document retrieval (e.g., greetings, how are you, general chat, system capabilities)"
        tool_descriptions.append(no_tools_desc)
        available_tool_keys.append("no_tools")

        # Add MCP server options dynamically
        if self.enable_mcp and self.mcp_server_tools:
            for server_tool in self.mcp_server_tools:
                # server_name = server_tool.server_name.upper()
                server_desc = server_tool.server_description
                capabilities = server_tool.capabilities

                # Format capabilities for clear understanding
                caps_text = ", ".join(capabilities)  # Show all capabilities

                tool_key = f"{server_tool.server_name.lower()}_agent"
                tool_desc = f"{tool_key.upper()}: {server_desc} - {caps_text}"
                tool_descriptions.append(tool_desc)
                available_tool_keys.append(tool_key)

        # Build JSON structure dynamically
        json_structure = {tool_key: "true/false" for tool_key in available_tool_keys}
        json_example = json.dumps(json_structure, indent=2)

        # Create routing prompt for JSON mode
        routing_prompt = f"""You must respond with valid JSON only.

Given this user query: "{query}"
Consider the conversation history above for context if available.

Which tools should be called to answer this question? Consider each tool carefully:

{chr(10).join(f'• {desc}' for desc in tool_descriptions)}

ROUTING GUIDELINES:
• NO_TOOLS: Use for conversational queries, greetings, personal questions, system capability questions
• GENERAL_RETRIEVAL: Use for broad CERN questions, general information, document searches, physics concepts, organizational info
• MCP servers: ONLY use if the query is specifically about that system's domain
• Be selective - most questions only need general_retrieval or no_tools
• Only select MCP servers if the query explicitly asks for their specific data

Examples:
• "How are you?" → no_tools: true, others: false
• "Hello" → no_tools: true, others: false
• "What can you do and what tools can you call?" → no_tools: true, others: false
• "Tell me about CERN" → general_retrieval: true, others: false
• "What experiments are at CERN?" → general_retrieval: true, others: false
• "What events are happening this week?" → indico_agent: true, others: false (if available)
• "Show me code repositories" → gitlab_agent: true, others: false (if available)
• "Latest scientific papers" → cds_agent: true, others: false (if available)
You can also select multiple tools if needed.

Return JSON with these exact keys and boolean values:
{json_example}

Only set to true if that tool is clearly needed for this specific query. If unsure, use general retrieval"""

        try:
            # Build chat history context for better routing decisions
            chat_history = user.format_user_chat_history(
                user.config.llm.k_last_qa_pairs
            )
            messages = []

            # Add chat history messages (same pattern as synthesis)
            for msg in chat_history:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))

            # Add the routing prompt
            messages.append(HumanMessage(content=routing_prompt))

            # Use lightweight LLM for routing decision with chat history
            routing_response = self.relevance_llm.invoke(messages)
            response_text = routing_response.content.strip()

            # Parse JSON response
            routing_decisions = json.loads(response_text)

            # Validate and clean up the decisions
            clean_decisions = {}
            for tool_key in available_tool_keys:
                if tool_key in routing_decisions:
                    clean_decisions[tool_key] = bool(routing_decisions[tool_key])
                else:
                    clean_decisions[tool_key] = False

            # Debug output
            selected_tools = [
                tool for tool, selected in clean_decisions.items() if selected
            ]
            if selected_tools:
                print(
                    f"🎯 Central router selected for '{query[:50]}...': {selected_tools}"
                )
            else:
                # Check if we should use no_tools instead of defaulting to general_retrieval
                print(f"⚠️ No tools selected by router for '{query[:50]}...'")
                # Only default to general_retrieval if no_tools wasn't explicitly considered
                if "no_tools" not in clean_decisions or not clean_decisions["no_tools"]:
                    print("   → Defaulting to general_retrieval")
                    clean_decisions["general_retrieval"] = True
                else:
                    print("   → Using no_tools (conversational query)")

            return clean_decisions  # noqa: TRY300

        except Exception as e:
            print(f"⚠️ Routing decision failed: {e}, defaulting to general_retrieval")
            return {"general_retrieval": True}

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        # Create tool node
        tool_node = ToolNode(self.tools)

        # Define the graph
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("agent", self.call_model)
        workflow.add_node("tools", tool_node)
        workflow.add_node("synthesis", self.synthesis)

        # Set entry point
        workflow.set_entry_point("agent")

        # Add conditional edges
        workflow.add_conditional_edges(
            "agent",
            self.should_continue,
            {
                "continue": "tools",
                "synthesis": "synthesis",
            },
        )
        workflow.add_edge("tools", "synthesis")
        workflow.add_edge("synthesis", END)

        return workflow.compile()

    def call_model(self, state: AgentState) -> AgentState:
        """Call the model with direct tool execution based on routing decisions."""
        original_query = state["query"]
        user = state["user"]
        stream_callback = state.get("stream_callback")
        debug_info = state.get("debug_info", [])
        tool_calls_made = state.get("tool_calls_made", [])
        urls = state.get("urls", [])
        contexts = state.get("contexts", [])

        # Create tool-specific query enhancements
        enhanced_queries = self._create_tool_specific_queries(original_query, user)

        debug_info.append(
            f"🔍 Starting comprehensive parallel retrieval for: {original_query}"
        )
        if enhanced_queries["graphrag_query"] != original_query:
            debug_info.append("📝 GraphRAG query enhanced with chat history context")

        # Get routing decisions from central router
        routing_decisions = self._route_tools(original_query, user)

        # Calculate selected tools for priority check
        selected_tools = [
            tool
            for tool, selected in routing_decisions.items()
            if selected and tool != "no_tools"
        ]

        # Check for no_tools case
        is_no_tools_query = (
            routing_decisions.get("no_tools", False) and not selected_tools
        )

        if is_no_tools_query:
            # For conversational queries, use regular LLM without tools
            plan_message = HumanMessage(
                content=f'You are a helpful AI assistant. The query "{original_query}" is conversational and doesn\'t require any document retrieval. Please provide a direct response.'
            )
            response = self.llm.invoke([plan_message])
            debug_info.append("💬 Handled as conversational query (no tools)")
        else:
            # DIRECT TOOL EXECUTION - Skip LLM tool selection, execute tools directly
            forced_tool_calls = []
            debug_info.append(
                f"🎯 Executing tools directly based on routing decisions: {routing_decisions}"
            )

            # Execute AccGPT tool if selected
            if (
                routing_decisions.get("general_retrieval", False)
                and self.sequential_accgpt_agent
            ):
                tool_id = str(uuid.uuid4())
                forced_tool_calls.append(
                    {
                        "name": "sequential_accgpt_agent",
                        "args": {"query": original_query},
                        "id": tool_id,
                    }
                )

                tool_calls_made.append(
                    {
                        "tool": "sequential_accgpt_agent",
                        "args": {"query": original_query},
                        "id": tool_id,
                    }
                )

                if stream_callback:
                    stream_callback(
                        {
                            "type": "tool_call",
                            "tool_name": "sequential_accgpt_agent",
                            "query": original_query,
                            "message": "🔧 Calling Sequential AccGPT Agent",
                            "stage": "tool_execution",
                        }
                    )

                debug_info.append("✅ Added Sequential AccGPT tool call")

            # Execute GraphRAG tool if selected
            if routing_decisions.get("general_retrieval", False) and self.graphrag_tool:
                graphrag_query = enhanced_queries["graphrag_query"]
                tool_id = str(uuid.uuid4())
                forced_tool_calls.append(
                    {
                        "name": "graphrag_search",
                        "args": {"query": graphrag_query},
                        "id": tool_id,
                    }
                )

                tool_calls_made.append(
                    {
                        "tool": "graphrag_search",
                        "args": {"query": graphrag_query},
                        "id": tool_id,
                    }
                )

                if stream_callback:
                    stream_callback(
                        {
                            "type": "tool_call",
                            "tool_name": "graphrag_search",
                            "query": graphrag_query,
                            "message": "🔧 Calling GraphRAG Search",
                            "stage": "tool_execution",
                        }
                    )

                debug_info.append("✅ Added GraphRAG tool call")

            # Handle MCP server routing decisions dynamically
            # Mirror the same discovery pattern used in _route_tools()
            if self.enable_mcp and self.mcp_server_tools:
                for server_tool in self.mcp_server_tools:
                    # Use same naming convention as router: server_name + "_agent"
                    agent_key = f"{server_tool.server_name.lower()}_agent"

                    if routing_decisions.get(agent_key, False):
                        # Found a match! Use this server tool
                        tool_id = str(uuid.uuid4())
                        forced_tool_calls.append(
                            {
                                "name": server_tool.tool.name,
                                "args": {"query": original_query},
                                "id": tool_id,
                            }
                        )
                        debug_info.append(
                            f"✅ Added {server_tool.server_name.upper()} MCP agent tool call"
                        )

                # Log if MCP agents were selected but none found
                mcp_agents_selected = [
                    key
                    for key in routing_decisions
                    if key.endswith("_agent") and routing_decisions[key]
                ]
                if mcp_agents_selected and not any(
                    routing_decisions.get(f"{st.server_name.lower()}_agent", False)
                    for st in self.mcp_server_tools
                ):
                    debug_info.append(
                        f"⚠️ MCP agents selected but no matching servers: {mcp_agents_selected}"
                    )

            if forced_tool_calls:
                # Create AIMessage with pre-determined tool calls
                response = AIMessage(
                    content=f"Executing {len(forced_tool_calls)} selected tools for comprehensive retrieval.",
                    tool_calls=[
                        ToolCall(name=tc["name"], args=tc["args"], id=tc["id"])
                        for tc in forced_tool_calls
                    ],
                )
                debug_info.append(
                    f"🚀 Created direct tool execution with {len(forced_tool_calls)} tool calls"
                )
            else:
                # Fallback to conversational response if no tools selected
                response = AIMessage(
                    content=f"I'll help you with '{original_query}'. Let me provide a response based on my knowledge."
                )
                debug_info.append(
                    "⚠️ No tools selected, falling back to direct response"
                )

        return {
            "messages": [response],
            "debug_info": debug_info,
            "tool_calls_made": tool_calls_made,
            "urls": urls,
            "contexts": contexts,
            "user": user,
            "query": original_query,
            "enhanced_queries": enhanced_queries,
            "stream_callback": stream_callback,
            "routing_decisions": routing_decisions,  # Store routing decisions for debugging
        }

    def should_continue(self, state: AgentState) -> str:
        """Determine if the agent should continue to tools or go to synthesis."""
        messages = state["messages"]
        last_message = messages[-1]

        # If the last message has tool calls, continue to tools
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "continue"

        # Otherwise, go to synthesis
        return "synthesis"

    def _create_tool_specific_queries(
        self, original_query: str, user: User
    ) -> dict[str, str]:
        """Create tool-specific query enhancements based on each tool's capabilities."""
        enhanced_queries = {
            "original_query": original_query,
            "graphrag_query": original_query,  # Will be enhanced if GraphRAG enabled
            "accgpt_query": original_query,  # AccGPT gets original + chat history
            "mcp_query": original_query,  # MCP gets original + chat history
        }

        # GraphRAG: Rephrase query with chat history context (it doesn't handle chat history natively)
        if (
            self.enable_graphrag
            and self.hybrid_enable_graphrag
            and self.llm_handler
            and len(user.chat_history["A"]) > 0
        ):
            try:
                # Use AccGPT's proven query rephrasing logic
                enhanced_graphrag_query = self.llm_handler.update_question(
                    user, original_query, rephrase_question=True
                )
                enhanced_queries["graphrag_query"] = enhanced_graphrag_query

                if enhanced_graphrag_query != original_query:
                    print(
                        f"📝 [DEBUG] GraphRAG query enhanced: '{original_query}' -> '{enhanced_graphrag_query}'"
                    )

            except Exception as e:
                print(f"⚠️ [DEBUG] GraphRAG query enhancement failed: {e}")
                # Fallback to original query
                enhanced_queries["graphrag_query"] = original_query

        return enhanced_queries

    def synthesis(self, state: AgentState) -> AgentState:
        """Synthesize all retrieved information."""
        messages = state["messages"]
        query = state["query"]
        stream_callback = state.get("stream_callback")
        debug_info = state.get("debug_info", [])
        urls = state.get("urls", [])
        contexts = state.get("contexts", [])

        debug_info.append("🔄 Starting comprehensive synthesis")

        # Collect all tool results
        tool_results = [
            {"tool": msg.name, "content": msg.content}
            for msg in messages
            if isinstance(msg, ToolMessage)
        ]

        debug_info.append(f"📊 Synthesizing {len(tool_results)} tool results")

        # Extract URLs and contexts from tool instances after execution
        self._extract_urls_and_contexts_from_tools(urls, contexts, debug_info)

        # Apply URL ranking (always) and optionally filter contexts
        original_context_count = len(contexts)
        original_url_count = len(urls)

        if self.use_context_filtering:
            # Old behavior: Filter both contexts and URLs
            filtered_contexts, filtered_urls, url_relevance_scores = (
                self._filter_contexts_with_llm(
                    contexts, urls, query, state["user"], debug_info
                )
            )

            # Update state with filtered results
            urls[:] = filtered_urls
            contexts[:] = filtered_contexts

            debug_info.append(
                f"✅ Context filtering enabled: {original_context_count} → {len(filtered_contexts)} contexts, {original_url_count} → {len(filtered_urls)} URLs"
            )
        else:
            # New behavior: Keep ALL contexts, but still get URL relevance scores for ranking
            _, _, url_relevance_scores = self._filter_contexts_with_llm(
                contexts, urls, query, state["user"], debug_info, ranking_only=True
            )

            debug_info.append(
                f"🔄 Context filtering disabled: keeping all {original_context_count} contexts, but ranking {original_url_count} URLs"
            )

        # Store relevance scores for URL ranking (used in both modes)
        self.url_relevance_scores = url_relevance_scores

        # Stream final status before generating answer
        if stream_callback:
            stream_callback(
                {
                    "type": "status",
                    "message": "**🧠 Gathered all contexts, now generating answer**",
                    "stage": "synthesis",
                }
            )

        # If no tool results, create empty tool results for proper synthesis
        if not tool_results:
            debug_info.append(
                "💬 No tools called - proceeding to synthesis with system identity"
            )
            # Create empty tool results so synthesis still occurs with proper system identity
            tool_results = []

        # Create synthesis prompt with date information
        synthesis_prompt = self._create_synthesis_prompt_with_date(
            query, tool_results, state["user"], urls, contexts
        )

        # Get chat history and create messages
        user = state["user"]
        chat_history = user.format_user_chat_history(user.config.llm.k_last_qa_pairs)

        # Convert chat history to LangChain message format
        messages = []
        for msg in chat_history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))

        # Add the current synthesis prompt (with ALL tools included in the prompt itself)
        messages.append(HumanMessage(content=synthesis_prompt))

        # Generate final response with chat history
        final_response = self.final_answer_llm.invoke(messages)

        debug_info.append("✅ Synthesis completed")

        # Write debug info to file for inspection
        debug_content = "\n".join(debug_info)
        with open("debug_info.txt", "w") as f:
            f.write(f"=== DEBUG INFO FOR QUERY: {query} ===\n")
            f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(debug_content)

        return {
            "messages": [final_response],
            "debug_info": debug_info,
            "urls": urls,
            "contexts": contexts,
            "user": state["user"],
            "query": state["query"],
            "tool_calls_made": state.get("tool_calls_made", []),
            "stream_callback": stream_callback,  # Pass the callback for streaming updates
            "enhanced_queries": state.get("enhanced_queries", {}),
            "routing_decisions": state.get(
                "routing_decisions", {}
            ),  # Include routing decisions
        }

    def _create_synthesis_prompt_with_date(
        self,
        query: str,
        tool_results: list[dict[str, Any]],
        user: User,
        urls: list[str],
        contexts: list[str],
    ) -> str:
        """Create comprehensive synthesis prompt with date information."""
        # Get date header information
        database = user.config.path.emb_data_path
        system_name = "agentic"  # Hybrid agent uses agentic system type
        date_header = extract_llm_header(database, system_type=system_name)

        prompt = f"""{date_header}

You are synthesizing comprehensive information from multiple CERN retrieval systems. Each system provides raw contexts/documents, not pre-synthesized answers.

        Original Question: {query}

        Retrieved Information:
        """

        source_counter = 1
        for result in tool_results:
            tool_name = result["tool"]

            # Handle AccGPT and GraphRAG - use filtered contexts or show nothing
            if (
                tool_name in ["sequential_accgpt_agent", "graphrag_search"]
                and self.use_context_filtering
            ):
                # Get filtered contexts for this specific tool
                tool_contexts = []

                if (
                    tool_name == "sequential_accgpt_agent"
                    and self.sequential_accgpt_agent
                ):
                    # Match AccGPT URLs to filtered contexts
                    for url in getattr(
                        self.sequential_accgpt_agent, "retrieved_urls", []
                    ):
                        if url in urls:  # URL passed filtering
                            url_index = urls.index(url)
                            if url_index < len(contexts):
                                tool_contexts.append(contexts[url_index])

                elif tool_name == "graphrag_search" and self.graphrag_tool:
                    # Match GraphRAG URLs to filtered contexts
                    for url in getattr(self.graphrag_tool, "retrieved_urls", []):
                        if url in urls:  # URL passed filtering
                            url_index = urls.index(url)
                            if url_index < len(contexts):
                                tool_contexts.append(contexts[url_index])

                if tool_contexts:
                    # Show filtered contexts
                    prompt += f"""
        === Source {source_counter}: {tool_name} (Filtered Contexts) ===
"""
                    if tool_name == "sequential_accgpt_agent":
                        prompt += f"Sequential AccGPT - {len(tool_contexts)} relevant contexts found:\n\n"
                        for j, context in enumerate(tool_contexts, 1):
                            prompt += (
                                f"=== AccGPT Context {j} ===\n{context.strip()}\n\n"
                            )
                    else:  # graphrag_search
                        prompt += f"GraphRAG - {len(tool_contexts)} relevant contexts found:\n\n"
                        for j, context in enumerate(tool_contexts, 1):
                            prompt += (
                                f"=== GraphRAG Context {j} ===\n{context.strip()}\n\n"
                            )

                    source_counter += 1
                elif "graphrag" in tool_name.lower():
                    # No filtered contexts - for GraphRAG, show graph entities/reports instead
                    # GraphRAG should still show graph-based results even if text contexts are filtered
                    prompt += f"""
        === Source {source_counter}: {tool_name} (Graph Entities & Community Reports) ===
        {result['content']}

        """
                    source_counter += 1
                elif tool_name == "sequential_accgpt_agent":
                    # Sequential AccGPT should show its agent-generated answer even without contexts
                    prompt += f"""
        === Source {source_counter}: {tool_name} (Agent Response) ===
        {result['content']}

        """
                    source_counter += 1
                else:
                    # For other tools (basic AccGPT), don't show anything when filtered out
                    prompt += f"""
        === {tool_name}: No relevant contexts found ===
        The filtering system determined that no information from {tool_name} was sufficiently relevant to include.

        """

            elif not self.use_context_filtering:
                # Filtering disabled - use original tool result
                prompt += f"""
        === Source {source_counter}: {tool_name} ===
        {result['content']}

        """
                source_counter += 1

            else:
                # MCP tools and other tools - use original result
                prompt += f"""
        === Source {source_counter}: {tool_name} ===
        {result['content']}

        """
                source_counter += 1

        # Add tool capability information for user capability questions
        available_tools = [tool.name for tool in self.tools]
        prompt += f"""

        AVAILABLE SYSTEM CAPABILITIES:
        High-level tools: {', '.join(available_tools)}"""

        # Add individual MCP tools if available
        if self.enable_mcp and self.mcp_manager:
            all_mcp_tools = self.mcp_manager.get_tools()
            if all_mcp_tools:
                prompt += """

        Individual MCP tools:"""
                for tool in all_mcp_tools:
                    if tool.name.lower() != "configure":
                        prompt += f"""
        - {tool.name}: {tool.description}"""

        prompt += f"""{date_header}

        SYNTHESIS INSTRUCTIONS:
        1. **FOCUS ON CORE INSIGHTS**: Answer the specific question directly with only the most relevant information
        2. **BE CONCISE**: Avoid lengthy explanations and unnecessary details
        3. **FILTER RIGOROUSLY**: Only include information that directly answers the user's question - exclude tangential or marginally relevant content. Do not overload the user with too much information.
        4. **NO URL CITATIONS**: The UI handles this automatically
        5. **STRUCTURED RESPONSE**: Use clear sections only when necessary for complex answers
        6. **FACTUAL ACCURACY**: Base responses strictly on the retrieved information - avoid speculation or hallucination. If you do not have enough information or contradicting information, say so.
        7. **CAPABILITY QUESTIONS**: If asked about available tools or capabilities, refer to the "Available System Capabilities" section above
        IMPORTANT NOTES:
        - AccGPT provides multiple raw contexts from its iterative searches (marked as "=== AccGPT Context N ===")
        - GraphRAG provides graph-based context chunks
        - MCP tools provide specialized data from external systems
        - Synthesize information from ALL sources to provide a comprehensive answer

        The most important thing is to not LIE. Make sure you only answer what you can answer based on the retrieved information. If you do not have enough information, say so.

        Direct, Focused Response:"""
        # Write prompt to file for debugging
        with open("synthesis_prompt.txt", "w") as f:
            f.write(prompt)
        return prompt

    def _extract_urls_and_contexts_from_tools(
        self, urls: list[str], contexts: list[str], debug_info: list[str]
    ) -> None:
        """Extract URLs and contexts from tool instances after execution."""
        debug_info.append("🔍 [DEBUG] Starting context extraction from tools...")
        print("🔍 [DEBUG] Starting context extraction from tools...")

        # Extract from Sequential AccGPT agent (if enabled)
        debug_msg = f"🔍 [DEBUG] Checking Sequential AccGPT agent: exists={self.sequential_accgpt_agent is not None}"
        debug_info.append(debug_msg)
        print(debug_msg)
        if self.sequential_accgpt_agent:
            urls_msg = f"🔍 [DEBUG] Sequential AccGPT URLs available: {len(self.sequential_accgpt_agent.urls) if self.sequential_accgpt_agent.urls else 0}"
            contexts_msg = f"🔍 [DEBUG] Sequential AccGPT contexts available: {len(self.sequential_accgpt_agent.contexts) if self.sequential_accgpt_agent.contexts else 0}"
            debug_info.append(urls_msg)
            debug_info.append(contexts_msg)
            print(urls_msg)
            print(contexts_msg)

            if self.sequential_accgpt_agent.urls:
                accgpt_urls = self.sequential_accgpt_agent.urls
                urls.extend(accgpt_urls)
                extract_msg = (
                    f"📎 Extracted {len(accgpt_urls)} URLs from Sequential AccGPT agent"
                )
                debug_info.append(extract_msg)
                print(extract_msg)

                # Extract contexts from Sequential AccGPT agent
                if self.sequential_accgpt_agent.contexts:
                    contexts.extend(self.sequential_accgpt_agent.contexts)
                    context_msg = f"📄 Extracted {len(self.sequential_accgpt_agent.contexts)} contexts from Sequential AccGPT agent"
                    debug_info.append(context_msg)
                    print(context_msg)
                else:
                    no_context_msg = (
                        "⚠️ [DEBUG] Sequential AccGPT agent has URLs but no contexts"
                    )
                    debug_info.append(no_context_msg)
                    print(no_context_msg)

        # Extract from GraphRAG tool
        graphrag_msg = f"🔍 [DEBUG] Checking GraphRAG tool: exists={self.graphrag_tool is not None}"
        debug_info.append(graphrag_msg)
        print(graphrag_msg)
        if self.graphrag_tool:
            urls_attr_msg = f"🔍 [DEBUG] GraphRAG has retrieved_urls attr: {hasattr(self.graphrag_tool, 'retrieved_urls')}"
            context_attr_msg = f"🔍 [DEBUG] GraphRAG has context attr: {hasattr(self.graphrag_tool, 'context')}"
            debug_info.append(urls_attr_msg)
            debug_info.append(context_attr_msg)
            print(urls_attr_msg)
            print(context_attr_msg)

            if hasattr(self.graphrag_tool, "retrieved_urls"):
                graphrag_urls = self.graphrag_tool.retrieved_urls
                debug_info.append(
                    f"🔍 [DEBUG] GraphRAG URLs available: {len(graphrag_urls) if graphrag_urls else 0}"
                )
                if graphrag_urls:
                    urls.extend(graphrag_urls)
                    debug_info.append(
                        f"📎 Extracted {len(graphrag_urls)} URLs from GraphRAG tool"
                    )

            # Extract individual contexts from GraphRAG tool
            if hasattr(self.graphrag_tool, "contexts") and self.graphrag_tool.contexts:
                contexts.extend(self.graphrag_tool.contexts)
                context_msg = f"📄 Extracted {len(self.graphrag_tool.contexts)} individual contexts from GraphRAG tool"
                debug_info.append(context_msg)
                print(context_msg)
            elif hasattr(self.graphrag_tool, "context") and self.graphrag_tool.context:
                # Fallback to single context attribute for backward compatibility
                contexts.append(self.graphrag_tool.context)
                fallback_msg = f"📄 Extracted single GraphRAG context ({len(self.graphrag_tool.context)} chars) - using fallback"
                debug_info.append(fallback_msg)
                print(fallback_msg)
            else:
                no_context_msg = (
                    "⚠️ [DEBUG] GraphRAG tool has no contexts or context available"
                )
                debug_info.append(no_context_msg)
                print(no_context_msg)

            # Debug available attributes
            attrs_msg = f"🔍 [DEBUG] GraphRAG tool attributes: {[attr for attr in dir(self.graphrag_tool) if not attr.startswith('_') and not callable(getattr(self.graphrag_tool, attr))]}"
            debug_info.append(attrs_msg)
            print(attrs_msg)

        # For MCP agent, we only extract contexts (ignore URLs as requested)
        # MCP contexts are already included in the tool results, so we don't need to extract them separately

        debug_info.append(f"🔍 [DEBUG] Total URLs after extraction: {len(urls)}")
        debug_info.append(
            f"🔍 [DEBUG] Total contexts after extraction: {len(contexts)}"
        )
        debug_info.append("✅ [DEBUG] Context extraction completed")

    def _rank_urls_by_relevance(
        self, urls: list[str], query: str, response: str, debug_info: list[str]
    ) -> tuple[list[str], list[float]]:
        """Rank URLs by relevance based on configured method and return URLs with confidence scores."""
        if not urls:
            debug_info.append("⚠️ No URLs to rank")
            return [], []

        # Get URL-to-chunk mappings from tools
        url_chunks = self._get_url_chunks(urls)

        if not url_chunks:
            debug_info.append(
                "⚠️ No URL chunks found, returning all URLs with default confidence"
            )
            return urls, [1.0] * len(urls)

        # Use cross-encoder ranking only
        if (
            self.hybrid_enable_accgpt
            and self.accgpt
            and hasattr(self.accgpt.RAG_handler, "ce_model")
            and self.accgpt.RAG_handler.ce_model
        ):
            return self._rank_urls_with_cross_encoder(
                url_chunks, query, response, debug_info
            )
        debug_info.append(
            "⚠️ Cross-encoder not available, returning all URLs with default confidence"
        )
        return urls, [1.0] * len(urls)

    def _get_url_chunks(self, urls: list[str]) -> dict[str, str]:
        """Extract URL-to-chunk mappings from tools."""
        url_chunks = {}

        # Get from Sequential AccGPT agent - URLs are already extracted
        # The agent handles its own URL-to-chunk mapping internally
        # For ranking purposes, we'll use a simplified approach

        # Get from GraphRAG tool
        if self.graphrag_tool and hasattr(self.graphrag_tool, "url_chunks"):
            url_chunks.update(
                {
                    url: chunk_text
                    for url, chunk_text in self.graphrag_tool.url_chunks.items()
                    if url in urls
                }
            )

        return url_chunks

    def _rank_urls_with_cross_encoder(
        self,
        url_chunks: dict[str, str],
        query: str,
        response: str,
        debug_info: list[str],
    ) -> tuple[list[str], list[float]]:
        """Rank URLs using cross-encoder model based on configured method."""
        try:
            temp_user = User(self.config, user_id=0)
            urls_list = list(url_chunks.keys())
            contexts = list(url_chunks.values())

            if self.rerank_method == "query":
                # Rank based on query only
                if self.accgpt is None:
                    return urls_list, [1.0] * len(urls_list)  # Default scores
                query_keyphrases = self.accgpt.LLM_handler.get_keyphrases(
                    temp_user, query
                )

                ranked_contexts, ranked_urls, scores = (
                    self.accgpt.RAG_handler.cross_encoder(
                        self.accgpt.RAG_handler.ce_model,
                        query,
                        query_keyphrases,
                        contexts,
                        urls_list,
                    )
                )
                ranking_desc = "query"

            elif self.rerank_method == "combined":
                # Combine query and response scores for more comprehensive ranking
                if self.accgpt is None:
                    return urls_list, [1.0] * len(urls_list)  # Default scores
                query_keyphrases = self.accgpt.LLM_handler.get_keyphrases(
                    temp_user, query
                )

                # Get raw scores directly from cross-encoder model
                ce_model = self.accgpt.RAG_handler.ce_model

                # Query scores (use query + keyphrases as in AccGPT)
                query_scores_raw = ce_model.predict([[query, t] for t in contexts])
                query_keyphrase_scores_raw = ce_model.predict(
                    [[query_keyphrases, t] for t in contexts]
                )
                query_combined_raw = [
                    (s1 + s2) / 2
                    for s1, s2 in zip(
                        query_scores_raw, query_keyphrase_scores_raw, strict=True
                    )
                ]

                # Response scores (use full response text only, no keyphrases)
                response_scores_raw = ce_model.predict(
                    [[response, t] for t in contexts]
                )

                # Average query and response scores
                combined_raw_scores = [
                    (q + r) / 2
                    for q, r in zip(
                        query_combined_raw, response_scores_raw, strict=True
                    )
                ]

                # Apply lenient filtering for unfiltered contexts
                max_value = (
                    np.max(combined_raw_scores) if len(combined_raw_scores) > 0 else 0
                )
                lower_bound = -5
                threshold_position = max(lower_bound, max_value - 5)

                # Filter URLs and scores based on threshold
                filtered_pairs = [
                    (i, score, urls_list[i])
                    for i, score in enumerate(combined_raw_scores)
                    if score >= threshold_position
                ]
                filtered_pairs.sort(key=lambda x: x[1], reverse=True)

                # Extract filtered results
                ranked_urls = [url for _, _, url in filtered_pairs]
                filtered_scores = [score for _, score, _ in filtered_pairs]

                # Rescale scores to [0.2, 0.95] range like AccGPT does
                original_min = -12.5
                original_max = 12.5
                new_min = 0.2
                new_max = 0.95
                scores = [
                    (score - original_min)
                    / (original_max - original_min)
                    * (new_max - new_min)
                    + new_min
                    for score in filtered_scores
                ]

                ranking_desc = "query+response (combined & rescaled)"

            else:  # default "response"
                # Rank based on response only (original behavior)
                if self.accgpt is None:
                    return urls_list, [1.0] * len(urls_list)  # Default scores
                response_keyphrases = self.accgpt.LLM_handler.get_keyphrases(
                    temp_user, response
                )

                ranked_contexts, ranked_urls, scores = (
                    self.accgpt.RAG_handler.cross_encoder(
                        self.accgpt.RAG_handler.ce_model,
                        response,
                        response_keyphrases,
                        contexts,
                        urls_list,
                    )
                )
                ranking_desc = "response"

            # Return all relevant URLs (threshold-filtered) with their confidence scores
            top_urls = ranked_urls
            confidence_scores = scores[: len(top_urls)]

            debug_info.append(
                f"🎯 Cross-encoder ranked {len(url_chunks)} URLs against {ranking_desc}, returning {len(top_urls)} relevant URLs"
            )
            debug_info.append(
                f"   Cross-encoder scores: {[f'{score:.3f}' for score in confidence_scores]}"
            )

            return top_urls, confidence_scores  # noqa: TRY300

        except Exception as e:
            debug_info.append(
                f"⚠️ Cross-encoder ranking failed: {e}, returning all URLs with default confidence"
            )
            urls_list = list(url_chunks.keys())
            return urls_list, [1.0] * len(urls_list)

    async def predict(
        self,
        query: str,
        user: User,
        stream_callback: Callable[[dict], None] | None = None,
    ) -> dict[str, Any]:
        """
        Execute comprehensive retrieval and synthesis.

        Args:
            query: The user's question
            user: User object with context and configuration

        Returns:
            Dictionary containing the comprehensive response and debug info
        """
        start_time = time.time()

        # Clean existing chat history to prevent hallucination
        self._clean_existing_chat_history(user)

        # Update user context in tools
        self._update_user_context(user, stream_callback)

        # Initialize state
        initial_state = AgentState(
            messages=[HumanMessage(content=query)],
            user=user,
            query=query,
            debug_info=[f"🎯 Query: {query}"],
            urls=[],
            contexts=[],
            stream_callback=stream_callback,
        )  # type: ignore

        # Execute the graph
        final_state = self.graph.invoke(initial_state)

        # Extract results
        final_message = final_state["messages"][-1]
        response = (
            final_message.content
            if hasattr(final_message, "content")
            else str(final_message)
        )

        # Collect debug information
        debug_info = final_state.get("debug_info", [])

        # Extract tool calls from state
        tool_calls_made = final_state.get("tool_calls_made", [])

        # Count tool usage
        tool_usage: dict[str, int] = {}
        for call in tool_calls_made:
            tool_name = call["tool"]
            tool_usage[tool_name] = tool_usage.get(tool_name, 0) + 1

        # Extract URLs and contexts from final state
        urls = final_state.get("urls", [])
        contexts = final_state.get("contexts", [])

        # Apply reranking or use filtered URLs based on configuration
        if self.use_context_filtering:
            # URLs are already filtered during synthesis - apply relevance-based confidence scores
            ranked_urls = urls
            confidence_scores = []

            # Apply relevance scores as confidence multipliers, sorted by relevance
            url_confidence_pairs = []
            for url in urls:
                relevance_score = self.url_relevance_scores.get(
                    url, 0.5
                )  # Default if not found
                # Convert relevance score to confidence (1.0 = directly useful, 0.8 = potentially useful, etc.)
                confidence_scores.append(relevance_score)
                url_confidence_pairs.append((url, relevance_score))

            # Sort by relevance score (highest first) for better ranking
            url_confidence_pairs.sort(key=lambda x: x[1], reverse=True)
            ranked_urls = [url for url, _ in url_confidence_pairs]
            confidence_scores = [score for _, score in url_confidence_pairs]

            avg_confidence = (
                sum(confidence_scores) / len(confidence_scores)
                if confidence_scores
                else 0.0
            )
            debug_info.append(
                f"📊 Using context filtering with relevance-based confidence scores (avg: {avg_confidence:.2f})"
            )
        else:
            # Context filtering disabled - return all URLs but still use relevance scores for confidence and ranking
            debug_info.append(
                "⚠️ Context filtering disabled - keeping all URLs but ranking by relevance scores"
            )

            # Apply relevance scores as confidence and sort by relevance (highest first)
            url_confidence_pairs = []
            for url in urls:
                relevance_score = self.url_relevance_scores.get(
                    url, 0.5
                )  # Default if not found
                url_confidence_pairs.append((url, relevance_score))

            # Sort by relevance score (highest first) for better ranking
            url_confidence_pairs.sort(key=lambda x: x[1], reverse=True)
            ranked_urls = [url for url, _ in url_confidence_pairs]
            confidence_scores = [score for _, score in url_confidence_pairs]

            avg_confidence = (
                sum(confidence_scores) / len(confidence_scores)
                if confidence_scores
                else 0.0
            )
            debug_info.append(
                f"📊 Using relevance-based ranking and confidence scores without filtering (avg: {avg_confidence:.2f})"
            )

        output = {
            "response": response,
            "query": query,
            "urls": urls,  # Filtered URLs
            "urls_ranked": ranked_urls,  # Same as urls (no reranking)
            "confidence": confidence_scores,  # Default confidence for filtered URLs
            "contexts": contexts,  # Add contexts for evaluation
            "tool_usage": tool_usage,
            "tool_calls_detail": tool_calls_made,
            "debug_info": debug_info,
            "total_tools_called": len(tool_calls_made),
        }

        if self.verbose:
            print("✅ Comprehensive retrieval completed")
            print(f"📊 Tool usage: {tool_usage}")
            if self.use_context_filtering:
                print(f"🔗 URLs collected: {len(urls)} filtered URLs")
            else:
                print(
                    f"🔗 URLs collected: {len(urls)} total, {len(ranked_urls)} top-ranked"
                )
            print(f"📄 Contexts collected: {len(contexts)}")
            print(f"🔍 Debug info: {len(debug_info)} steps")
            print(f"Total time taken: {time.time() - start_time:.2f} seconds")

        # Update user's chat history with the new question-answer pair
        final_user = final_state["user"]
        final_user.chat_history["Q"].append(query)

        # Extract only the final answer for chat history (prevents hallucination)
        clean_answer = self._extract_final_answer(response)
        final_user.chat_history["A"].append(clean_answer)

        debug_info.append("💾 Updated user chat history with new Q&A pair")
        debug_info.append(f"Latest user chat history: {final_user.chat_history}")

        # Write debug info to file for inspection (always save, regardless of synthesis path)
        debug_content = "\n".join(debug_info)
        with open("debug_info.txt", "w") as f:
            f.write(f"=== DEBUG INFO FOR QUERY: {query} ===\n")
            f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(debug_content)

        return output

    def _filter_contexts_with_llm(
        self,
        contexts: list[str],
        urls: list[str],
        query: str,
        user: User,
        debug_info: list[str],
        ranking_only: bool = False,
    ) -> tuple[list[str], list[str], dict[str, float]]:
        """Filter contexts using LLM classification for relevance scoring and optional filtering."""
        if not contexts or not urls:
            debug_info.append("⚠️ No contexts or URLs to filter")
            return contexts, urls, {}

        # Step 1: Remove duplicates based on URL + chunk number (same as before)
        url_context_pairs = list(zip(urls, contexts, strict=False))
        unique_pairs = []
        seen_url_chunks = set()

        for url, context in url_context_pairs:
            url_chunk_key = url  # Use full URL as key (includes chunk info)
            if url_chunk_key not in seen_url_chunks:
                seen_url_chunks.add(url_chunk_key)
                unique_pairs.append((url, context))

        debug_info.append(
            f"🔄 Duplicate removal: {len(url_context_pairs)} → {len(unique_pairs)} unique URL-context pairs"
        )

        if not unique_pairs:
            return [], [], {}

        # Step 2: Use fast sync API for relevance filtering/scoring
        if ranking_only:
            debug_info.append(
                "🏷️ Using LLM classification for URL ranking only (keeping all contexts)"
            )
        else:
            debug_info.append(
                "🚀 Using fast sync API for immediate LLM relevance filtering"
            )

        relevant_pairs, url_relevance_scores = self._sync_filter_contexts(
            unique_pairs, query, user, debug_info
        )

        if ranking_only:
            # Ranking only mode: return ALL contexts but sorted by relevance scores for optimal LLM synthesis
            debug_info.append(
                f"🏷️ LLM ranking: scored {len(unique_pairs)} contexts, keeping ALL and sorting by relevance for synthesis"
            )
            # Sort contexts by relevance score (highest first) for better LLM synthesis
            sorted_pairs = sorted(
                unique_pairs,
                key=lambda pair: url_relevance_scores.get(pair[0], 0.5),
                reverse=True,
            )
            sorted_urls, sorted_contexts = zip(*sorted_pairs, strict=False)
            return list(sorted_contexts), list(sorted_urls), url_relevance_scores

        # Traditional filtering mode
        debug_info.append(
            f"🤖 Sync API relevance filtering: {len(unique_pairs)} → {len(relevant_pairs)} contexts (filtered {len(unique_pairs) - len(relevant_pairs)} low-quality contexts)"
        )

        if not relevant_pairs:
            # If no contexts pass LLM filtering, respect the decision - no contexts are relevant
            debug_info.append(
                "🔍 All contexts were filtered out as not relevant to the query"
            )
            return [], [], {}

        # Sort filtered contexts by relevance score (highest first) for optimal LLM synthesis
        sorted_relevant_pairs = sorted(
            relevant_pairs,
            key=lambda pair: url_relevance_scores.get(pair[0], 0.5),
            reverse=True,
        )

        # Separate URLs and contexts from sorted filtered results
        filtered_urls, filtered_contexts = zip(*sorted_relevant_pairs, strict=False)
        return list(filtered_contexts), list(filtered_urls), url_relevance_scores

    def _sync_filter_contexts(
        self,
        url_context_pairs: list[tuple[str, str]],
        query: str,
        user: User,
        debug_info: list[str],
    ) -> tuple[list[tuple[str, str]], dict[str, float]]:
        """Fallback sync filtering using regular API calls with selective relevance scoring."""
        relevant_pairs = []
        relevance_counts = {
            "DIRECTLY_USEFUL": 0,
            "VERY_USEFUL": 0,
            "SOMEWHAT_USEFUL": 0,
            "MINIMALLY_USEFUL": 0,
            "NOT_USEFUL": 0,
            "IRRELEVANT": 0,
            "UNKNOWN": 0,
        }
        url_relevance_scores = {}  # Store relevance scores for confidence adjustment

        for url, context in url_context_pairs:
            try:
                # Build chat history context for better relevance decisions (same pattern as routing/synthesis)
                chat_history = user.format_user_chat_history(
                    user.config.llm.k_last_qa_pairs
                )
                messages = []

                # Add chat history messages
                for msg in chat_history:
                    if msg["role"] == "user":
                        messages.append(HumanMessage(content=msg["content"]))
                    elif msg["role"] == "assistant":
                        messages.append(AIMessage(content=msg["content"]))

                # Create relevance prompt and add it
                relevance_prompt = self._create_relevance_prompt(query, context)
                messages.append(HumanMessage(content=relevance_prompt))

                response = self.context_filter_llm.invoke(messages)
                response_text = response.content.strip().upper()

                # Count relevance ratings and filter - check most specific matches first to avoid substring conflicts
                if "DIRECTLY_USEFUL" in response_text:
                    relevance_counts["DIRECTLY_USEFUL"] += 1
                    relevant_pairs.append((url, context))
                    url_relevance_scores[url] = 0.9  # Highest confidence
                elif "VERY_USEFUL" in response_text:
                    relevance_counts["VERY_USEFUL"] += 1
                    relevant_pairs.append((url, context))
                    url_relevance_scores[url] = 0.8  # High confidence
                elif "SOMEWHAT_USEFUL" in response_text:
                    relevance_counts["SOMEWHAT_USEFUL"] += 1
                    relevant_pairs.append((url, context))
                    url_relevance_scores[url] = 0.6  # Medium-high confidence
                elif "MINIMALLY_USEFUL" in response_text:
                    relevance_counts["MINIMALLY_USEFUL"] += 1
                    # Filter out - minimally useful is not worth including
                elif "NOT_USEFUL" in response_text:
                    relevance_counts["NOT_USEFUL"] += 1
                    # Filter out - not useful for answering
                elif "IRRELEVANT" in response_text:
                    relevance_counts["IRRELEVANT"] += 1
                    # Filter out - completely irrelevant
                else:
                    relevance_counts["UNKNOWN"] += 1
                    relevant_pairs.append(
                        (url, context)
                    )  # Keep unknown as safety fallback
                    url_relevance_scores[url] = (
                        0.4  # Lower confidence for unknown but still passes threshold
                    )

            except Exception as e:
                debug_info.append(
                    f"⚠️ Sync filtering error for context, keeping it: {e}"
                )
                relevance_counts["UNKNOWN"] += 1
                relevant_pairs.append((url, context))
                url_relevance_scores[url] = (
                    0.4  # Default score for errors (same as unknown)
                )

        debug_info.append(
            f"📊 Relevance scores: Direct={relevance_counts['DIRECTLY_USEFUL']}, Very={relevance_counts['VERY_USEFUL']}, Somewhat={relevance_counts['SOMEWHAT_USEFUL']}, Minimal={relevance_counts['MINIMALLY_USEFUL']}, NotUseful={relevance_counts['NOT_USEFUL']}, Irrelevant={relevance_counts['IRRELEVANT']}, Unknown={relevance_counts['UNKNOWN']}"
        )
        print(
            f"📊 Relevance scores: Direct={relevance_counts['DIRECTLY_USEFUL']}, Very={relevance_counts['VERY_USEFUL']}, Somewhat={relevance_counts['SOMEWHAT_USEFUL']}, Minimal={relevance_counts['MINIMALLY_USEFUL']}, NotUseful={relevance_counts['NOT_USEFUL']}, Irrelevant={relevance_counts['IRRELEVANT']}, Unknown={relevance_counts['UNKNOWN']}"
        )
        return relevant_pairs, url_relevance_scores

    def _create_relevance_prompt(self, query: str, context: str) -> str:
        """Create a relevance checking prompt. Chat history is now handled via message array."""
        return f"""Rate how useful this context is for answering the current question, considering the conversation history above if available.

Current Question: "{query}"

Context: {context}

Choose EXACTLY one of these six usefulness levels:
- DIRECTLY_USEFUL: Contains the exact answer or critical facts needed to answer the question
- VERY_USEFUL: Contains important supporting information that significantly helps answer the question
- SOMEWHAT_USEFUL: Contains some information that could help answer the question
- MINIMALLY_USEFUL: Related to the topic but provides minimal help for answering this specific question
- NOT_USEFUL: Connected to the topic but doesn't actually help answer this specific question
- IRRELEVANT: No connection to the question or topic

Respond with only one of the six options above."""

    def _update_user_context(self, user: User, stream_callback: Any = None) -> None:
        """Update user context in tools that need it."""
        # Update Sequential AccGPT agent user context and stream callback (if enabled)
        if self.sequential_accgpt_agent:
            self.sequential_accgpt_agent.user = user
            self.sequential_accgpt_agent.stream_callback = stream_callback
            self.sequential_accgpt_agent.reset()

        # Update MCP server tools
        for server_tool in self.mcp_server_tools:
            server_tool.user = user
            server_tool.stream_callback = stream_callback
            if hasattr(server_tool, "reset"):
                server_tool.reset()  # Reset any state from previous queries

        # Update GraphRAG tool user context and add stream callback (if enabled)
        if self.graphrag_tool:
            self.graphrag_tool.user = user
            self.graphrag_tool.reset()  # Reset URLs and contexts from previous queries
            # Add stream callback to user object for GraphRAG to access
            user.stream_callback = stream_callback  # type: ignore

        # Update other tools
        for tool in self.tools:
            if hasattr(tool, "func") and hasattr(tool.func, "__self__"):
                tool_instance = tool.func.__self__
                if hasattr(tool_instance, "user"):
                    tool_instance.user = user
                    if hasattr(tool_instance, "reset"):
                        tool_instance.reset()

    def _extract_final_answer(self, response: str) -> str:
        """Extract only the final answer from agent response for clean chat history."""
        marker = "**🎯 Final Response:**"

        if marker in response:
            # Split on the marker and take everything after it
            parts = response.split(marker, 1)
            if len(parts) > 1:
                clean_answer = parts[1].strip()

                # Remove sources section if present (keep answer clean)
                if "### 📚 Sources" in clean_answer:
                    clean_answer = clean_answer.split("### 📚 Sources")[0].strip()

                return clean_answer if clean_answer else response

        # Fallback: return original response if marker not found
        return response

    def _clean_existing_chat_history(self, user: User) -> None:
        """Clean existing chat history responses to prevent hallucination."""
        cleaned_answers = []
        for answer in user.chat_history["A"]:
            cleaned_answer = self._extract_final_answer(answer)
            cleaned_answers.append(cleaned_answer)

        # Update chat history with cleaned responses
        user.chat_history["A"] = cleaned_answers

    def close(self) -> None:
        """Clean up resources."""
        if self.mcp_manager:
            asyncio.run(self.mcp_manager.close())
        print("🔒 Comprehensive LangGraph Agent closed")

# ruff: noqa: FBT001, FBT002

"""
MCP Server Tool - Individual LangChain tools for specific MCP servers.
Creates specialized tools per MCP server (Indico, GitLab, Jira, etc.) with server-specific
descriptions and relevance checking.
"""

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
    """Input for MCP Server tool."""

    query: str = Field(
        description="The query that requires this specific MCP server. Should be relevant to the server's capabilities."
    )
    context: str = Field(
        default="", description="Optional context from previous retrieval steps"
    )


class MCPServerTool:
    """A LangChain tool for a specific MCP server (e.g., Indico, GitLab, Jira).

    Each server gets its own specialized tool with:
    - Server-specific description and capabilities
    - Individual relevance checking
    - Dedicated agent with only that server's tools
    - Targeted error handling and logging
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
    ) -> None:
        """Initialize MCP server tool for a specific server.

        Args:
            server_name: Name of the MCP server (e.g., 'indico', 'gitlab')
            server_description: What this server is good for
            capabilities: List of specific capabilities this server provides
            mcp_tools: List of LangChain tools from this specific MCP server
            config: AccGPT configuration dictionary
            user: User object for context
        """
        self.server_name = server_name.lower()
        self.server_description = server_description
        self.capabilities = capabilities
        self.mcp_tools = mcp_tools
        self.config = config
        self.user = user
        self.stream_callback = stream_callback

        # Initialize LLM with same configuration as working agent
        # Using ChatOpenAI for full control over base_url (works with LiteLLM proxy)
        self.llm = ChatOpenAI(
            api_key=config["api"]["groq_api"]["api_key"],
            base_url=config["api"]["groq_api"]["base_url"],
            model=config["agentic_rag"]["agentic_groq_model"],
            temperature=config["llm"]["generate_params"]["temperature"],
            max_tokens=config["llm"]["generate_params"]["max_new_tokens"],
            model_kwargs={
                "tool_choice": "auto",
                "parallel_tool_calls": False,  # Sequential for reliability
            },
        )

        # Initialize relevance checking LLM (lightweight model)
        self.relevance_llm = ChatOpenAI(
            api_key=config["api"]["groq_api"]["api_key"],
            base_url=config["api"]["groq_api"]["base_url"],
            model=config["api"]["groq_api"][
                "model"
            ],  # Fast model for relevance checking
            temperature=0.1,
            max_tokens=50,  # Very short response needed
        )

        # Initialize memory for the internal agent
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            input_key="input",
            output_key="output",
        )

        # Create agent executor if we have MCP tools
        self.agent_executor = None
        if self.mcp_tools:
            self._initialize_tool_calling_agent()

        # Create the LangChain tool with server-specific name and description
        self.tool = self._create_langchain_tool()

    def _create_langchain_tool(self) -> Any:
        """Create the LangChain tool for this specific MCP server."""
        tool_name = f"{self.server_name}_agent"

        # Create detailed tool description
        capabilities_text = "\n            - ".join(self.capabilities)
        tool_description = f"""Specialized agent for {self.server_name.upper()} - {self.server_description}.

        This agent can:
            - {capabilities_text}

        Use this when the query specifically requires {self.server_name.upper()} functionality that isn't available in the document database.

        Best for queries about: {', '.join(self.capabilities)}...
        """

        @tool(tool_name, args_schema=MCPServerToolInput, return_direct=False)
        def server_agent_tool(query: str, context: str = "") -> str:
            return self._run(query, context)

        # Update the tool's description
        server_agent_tool.description = tool_description

        return server_agent_tool

    def is_relevant_for_query(self, query: str) -> bool:
        """Check if this specific MCP server is relevant for the query."""
        try:
            # Create server-specific relevance prompt
            relevance_prompt = f"""Given this user query: "{query}"

Would {self.server_name.upper()} be helpful for answering this question?

{self.server_name.upper()} specializes in: {self.server_description}

{self.server_name.upper()} capabilities:
{chr(10).join(f'- {cap}' for cap in self.capabilities)}

Answer only "YES" or "NO":"""

            response = self.relevance_llm.invoke(
                [HumanMessage(content=relevance_prompt)]
            )
            answer = response.content.strip().upper()

            is_relevant = answer == "YES"

            if is_relevant:
                print(
                    f"🎯 {self.server_name.upper()} determined relevant for: {query[:50]}..."
                )

            return is_relevant  # noqa: TRY300

        except Exception as e:
            print(f"⚠️ Error checking {self.server_name} relevance: {e}")
            return False

    def _generate_tool_descriptions(self) -> str:
        """Generate formatted tool descriptions from this server's MCP tools."""
        descriptions = []
        for mcp_tool in self.mcp_tools:
            tool_name = mcp_tool.name
            tool_desc = mcp_tool.description
            descriptions.append(f"        - **{tool_name}**: {tool_desc}")
        return "\n".join(descriptions)

    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Create server-specific prompt template with date context."""
        tool_descriptions = self._generate_tool_descriptions()

        # Get current date context for temporal queries
        try:
            from accgpt_v2.llm import extract_llm_header

            database = self.config["path"]["emb_data_path"]
            date_header = extract_llm_header(database, system_type="agentic")
        except Exception as e:
            print(f"⚠️ Could not get date context for MCP agent: {e}")
            date_header = "Current date information not available."

        system_prompt = f"""{date_header}

You are an expert assistant specialized in {self.server_name.upper()} - {self.server_description}.

You have access to these {self.server_name.upper()} tools:
{tool_descriptions}

{self.server_name.upper()} specializes in:
{chr(10).join(f'- {cap}' for cap in self.capabilities)}

Tool Usage Guidelines:
- IMPORTANT: For boolean parameters, always use true or false (not "true" or "false" strings)
- Use simple search terms without quotes or special characters
- If a tool call fails, try a different approach or simpler search terms
- Focus on {self.server_name.upper()}-specific functionality

Follow these guidelines:
1. ALWAYS call relevant {self.server_name.upper()} tools to fetch information
2. If initial queries yield insufficient results, try different search terms or approaches
3. If a tool call fails, continue with available information rather than stopping
4. ALWAYS provide a final answer, even if some tools failed or information is limited
5. Use previous tool results to inform subsequent steps
6. If you want to use a tool, call it directly with the required parameters.
Do not give explanations or ask for confirmation, or any other text apart from the tool call!

If you don't think any of the tools are relevant, answer the user directly. Only when the question is not meant for this server.

When you have gathered enough information OR attempted the relevant tools, answer the user directly (plain text, no JSON needed then).
All responses should prioritize tool calls over text until you have sufficient information.
Always match tool schemas - boolean parameters are true/false, integers are numbers (not strings).
        """

        return ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder("agent_scratchpad"),
            ]
        )

    def _initialize_tool_calling_agent(self) -> None:
        """Initialize the internal tool calling agent with this server's tools."""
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
                handle_parsing_errors=f"The previous {self.server_name} tool call failed. Continue with your task using available information. If you have enough information to answer the user's question, provide your response now. Otherwise, try a different tool or approach.",
                verbose=True,
                return_intermediate_steps=True,
                max_execution_time=60,  # Server-specific timeout
            )

            print(
                f"✅ Initialized {self.server_name.upper()} agent with {len(self.mcp_tools)} tools"
            )

        except Exception as e:
            print(f"⚠️ Failed to initialize {self.server_name.upper()} agent: {e}")
            self.agent_executor = None

    def _run(self, query: str, context: str = "") -> str:
        """Execute this server's MCP agent."""
        start_time = time.time()
        print(
            f"🔧 [{self.server_name.upper()} Agent] Starting workflow for: {query[:50]}..."
        )

        if not self.agent_executor:
            return f"{self.server_name.upper()} Agent is not available - no tools configured or initialization failed."

        try:
            # Send streaming update for server start
            if self.stream_callback:
                self.stream_callback(
                    {
                        "type": "mcp_server_start",
                        "message": f"   🌐 {self.server_name.upper()}: {query[:50]}{'...' if len(query) > 50 else ''}",  # noqa: PLR2004
                        "stage": "mcp_execution",
                        "server": self.server_name,
                        "query": query,
                    }
                )

            # Clear memory for fresh start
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

            # Prepare input with context
            agent_input = query
            if context.strip():
                agent_input = (
                    f"Context from previous retrieval:\n{context}\n\nQuestion: {query}"
                )

            # Execute the agent
            result = self.agent_executor.invoke({"input": agent_input})
            final_answer = result["output"]
            intermediate_steps = result.get("intermediate_steps", [])

            # Extract raw tool outputs and stream individual tool calls
            tool_outputs = []
            for i, (action, observation) in enumerate(intermediate_steps, 1):
                tool_name = getattr(action, "tool", "unknown")
                tool_input = getattr(action, "tool_input", {})

                # Extract key parameters for display
                param_summary = ""
                if isinstance(tool_input, dict):
                    # Show the most relevant parameters
                    if "term" in tool_input:
                        param_summary = f" (term: {tool_input['term'][:30]}{'...' if len(str(tool_input['term'])) > 30 else ''})"  # noqa: PLR2004
                    elif "event_id" in tool_input:
                        param_summary = f" (event_id: {tool_input['event_id']})"
                    elif "query" in tool_input:
                        param_summary = f" (query: {tool_input['query'][:30]}{'...' if len(str(tool_input['query'])) > 30 else ''})"  # noqa: PLR2004
                    elif "search" in tool_input or "search_term" in tool_input:
                        if "search" in tool_input:
                            param_summary = f" (search: {tool_input['search'][:30]}{'...' if len(str(tool_input['search'])) > 30 else ''})"  # noqa: PLR2004
                        else:
                            param_summary = f" (search_term: {tool_input['search_term'][:30]}{'...' if len(str(tool_input['search_term'])) > 30 else ''})"  # noqa: PLR2004

                # Send streaming update for each individual MCP tool call
                if self.stream_callback:
                    self.stream_callback(
                        {
                            "type": "mcp_tool_call",
                            "message": f"      🔍 {tool_name}{param_summary}",
                            "stage": "mcp_tool_execution",
                            "server": self.server_name,
                            "tool_name": tool_name,
                            "parameters": param_summary,
                            "step": i,
                        }
                    )

                tool_outputs.append(f"Tool {i} ({tool_name}):\n{observation}")

            # Format server-specific response with raw tool outputs
            if tool_outputs:
                response_parts = [
                    f"{self.server_name.upper()} Agent Tool Outputs:",
                    "",
                    "\n\n".join(tool_outputs),
                ]
            else:
                response_parts = [
                    f"{self.server_name.upper()} Agent: No tool outputs available",
                ]

            # Add debug info about steps
            response_parts.extend(
                [
                    "",
                    f"({len(intermediate_steps)} {self.server_name} tool interactions performed)",
                ]
            )
            response_parts.append(
                "Final Answer by the agent after taking the above steps:"
            )
            response_parts.append(final_answer)

            execution_time = time.time() - start_time
            print(
                f"✅ [{self.server_name.upper()} Agent] Completed in {execution_time:.2f}s with {len(intermediate_steps)} tool calls"
            )

            return "\n".join(response_parts)

        except Exception as e:
            execution_time = time.time() - start_time
            print(
                f"❌ [{self.server_name.upper()} Agent] Failed after {execution_time:.2f}s: {e}"
            )

            return f"{self.server_name.upper()} Agent encountered an error: {e!s}"

    def reset(self) -> None:
        """Reset any stateful components."""
        if self.memory:
            self.memory.clear()


class MCPServerToolFactory:
    """Factory for creating MCP server tools with predefined configurations."""

    # Server configurations with descriptions and capabilities
    SERVER_CONFIGS: ClassVar[dict[str, dict[str, Any]]] = {
        "indico": {
            "description": "CERN's event management and conference system",
            "capabilities": [
                "Search for CERN events, conferences, and meetings",
                "Find workshops, seminars, and presentations",
                "Get event details, schedules, and participants",
                "Search conference rooms and venues",
                "Access event categories and hierarchies",
                "ONLY call this tool when the query is specifically about events, conferences, presentations etc. Not for general questions.",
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
                "Access CI/CD pipeline information",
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
                "Access team assignments and workloads",
            ],
        },
        "cds": {
            "description": "CERN Document Server for scientific publications and documents",
            "capabilities": [
                "Search CERN scientific publications, reports, and preprints",
                "Access paper metadata, abstracts, and author information",
                "Find documents by experiment (ATLAS, CMS, ALICE, LHCb)",
                "Retrieve publication files and references",
                "Search by DOI, report number, subject, or date range",
                "Access theses, conference papers, and technical notes",
                "ONLY call this tool when the query is VERY CLEARLY about scientific publications or documents, not for general questions.",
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
    ) -> MCPServerTool | None:
        """Create a server tool with predefined configuration.

        Args:
            server_name: Name of the MCP server
            mcp_tools: List of LangChain tools from this server
            config: AccGPT configuration
            user: User object

        Returns:
            MCPServerTool instance or None if server not configured
        """
        server_config = cls.SERVER_CONFIGS.get(server_name.lower())
        if not server_config:
            print(f"⚠️ Unknown MCP server: {server_name}")
            return None

        if not mcp_tools:
            print(f"⚠️ No tools available for {server_name}")
            return None

        return MCPServerTool(
            server_name=server_name,
            server_description=server_config["description"],
            capabilities=server_config["capabilities"],
            mcp_tools=mcp_tools,
            config=config,
            user=user,
            stream_callback=stream_callback,
        )

    @classmethod
    def get_available_servers(cls) -> list[str]:
        """Get list of available server configurations."""
        return list(cls.SERVER_CONFIGS.keys())

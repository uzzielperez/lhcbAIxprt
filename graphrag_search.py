from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import tiktoken
from graphrag.api.query import drift_search, global_search
from graphrag.callbacks.noop_query_callbacks import NoopQueryCallbacks
from graphrag.config.embeddings import entity_description_embedding
from graphrag.config.load_config import load_config
from graphrag.query.context_builder.conversation_history import (
    ConversationHistory,
    ConversationRole,
)
from graphrag.query.factory import get_local_search_engine
from graphrag.query.indexer_adapters import (
    read_indexer_covariates,
    read_indexer_entities,
    read_indexer_relationships,
    read_indexer_reports,
    read_indexer_text_units,
)
from graphrag.utils.api import get_embedding_store, load_search_prompt

from accgpt_v2.accgpt import ACCGPT
from accgpt_v2.helpers import extract_llm_header
from accgpt_v2.user import User


class GraphRAGSearch:
    """Convenience wrapper around GraphRAG with a cached local setup."""

    _DELEGATED_IMPL: ClassVar[dict[str, Any]] = {
        "global": global_search,
        "drift": drift_search,
    }

    def __init__(self, cdict: dict[str, Any]) -> None:
        gr_cfg = cdict["graph_rag"]
        self.config = cdict
        self._default_kind = gr_cfg["kind"].lower()
        if self._default_kind not in ("local", *self._DELEGATED_IMPL):
            msg = "graph_rag.kind must be 'local', 'global', or 'drift'"
            raise ValueError(msg)

        self._output_dir = Path(gr_cfg["output_dir"]).expanduser().absolute()
        self._root_dir = Path(gr_cfg["root_dir"]).expanduser().absolute()
        tiktoken.model.MODEL_TO_ENCODING.setdefault(gr_cfg["model_id"], "cl100k_base")

        self._bundle = self._load_parquet_bundle(self._output_dir)
        self._gr_config = load_config(root_dir=self._root_dir)

        # heavy shared local data (community_level=0 avoids NaN bug)
        self._local_cached = self._prepare_local_shared()

        # Initialize AccGPT instance for superior text retrieval
        self.accgpt = ACCGPT(self.config)

    async def predict(
        self,
        query: str,
        user: User,  # now used for chat history sync
        *,
        kind: str | None = None,
        response_type: str = "text",
        **extra: Any,
    ) -> tuple[str, dict] | tuple[str, dict, list[str], Any]:
        kind = (kind or self._default_kind).lower()
        if kind == "local":
            return await self._run_local_with_history(query, user, response_type)

        if kind not in self._DELEGATED_IMPL:
            msg = f"Unknown kind {kind!r}"
            raise ValueError(msg)

        fn = self._DELEGATED_IMPL[kind]
        params = {
            "config": self._gr_config,
            "entities": self._bundle["entities"],
            "communities": self._bundle["communities"],
            "community_reports": self._bundle["community_reports"],
            "community_level": 2 if kind == "global" else 0,
            "covariates": self._bundle["covariates"],
            "response_type": response_type,
            "query": query,
        }
        if kind == "global":
            params["dynamic_community_selection"] = True
        else:  # drift
            params.update(
                text_units=self._bundle["text_units"],
                relationships=self._bundle["relationships"],
            )
        params.update(extra)
        sig = inspect.signature(fn)
        safe = {k: v for k, v in params.items() if k in sig.parameters}
        return await fn(**safe)

    def _prepare_local_shared(self) -> dict[str, Any]:
        """Run the heavy indexing step once (community_level=0)."""
        t0 = time.perf_counter()
        vec_args = {
            name: store.model_dump()
            for name, store in self._gr_config.vector_store.items()
        }
        emb_store = get_embedding_store(vec_args, entity_description_embedding)

        idx_start = time.perf_counter()
        database = self.config["path"]["emb_data_path"]
        date_information = extract_llm_header(database, system_type="graphrag")
        shared = {
            "entities": read_indexer_entities(
                self._bundle["entities"], self._bundle["communities"], 0
            ),
            "reports": read_indexer_reports(
                self._bundle["community_reports"], self._bundle["communities"], 0
            ),
            "text_units": read_indexer_text_units(self._bundle["text_units"]),
            "relationships": read_indexer_relationships(self._bundle["relationships"]),
            "covariates": (
                read_indexer_covariates(self._bundle["covariates"])
                if self._bundle["covariates"] is not None
                else []
            ),
            "emb_store": emb_store,
            "prompt": date_information
            + load_search_prompt(self._root_dir, self._gr_config.local_search.prompt),  # type: ignore
        }
        print(
            f"[GraphRAGSearch] Heavy indexing done in {time.perf_counter() - idx_start:.2f}s "
            f"(total {time.perf_counter() - t0:.2f}s)."
        )
        return shared

    def textunit_to_url(self, tu_uuid: str) -> str:  # noqa: PLR0911
        """Map a TextUnit UUID to its source document URL."""
        try:
            # Convert to int safely
            tu_id_int = int(tu_uuid) + 1

            # Check if text_units DataFrame exists and has the column
            if "text_units" not in self._bundle:
                return "no-url-found"

            text_units_df = self._bundle["text_units"]
            if "human_readable_id" not in text_units_df.columns:  # type: ignore
                return "no-url-found"

            tu_mask = text_units_df["human_readable_id"] == tu_id_int  # type: ignore
            if not tu_mask.any():
                return "no-url-found"

            doc_ids_series = text_units_df.loc[tu_mask, "document_ids"]  # type: ignore
            doc_uuid = doc_ids_series.iloc[0][0]

            # Check documents DataFrame
            if "documents" not in self._bundle:
                return "no-url-found"

            documents_df = self._bundle["documents"]
            doc_mask = documents_df["id"] == doc_uuid  # type: ignore
            if not doc_mask.any():
                return "no-url-found"

            meta = documents_df.loc[doc_mask, "metadata"].iloc[0]  # type: ignore
            return (
                meta.get("url", "no-url-found")
                if hasattr(meta, "get")
                else "no-url-found"
            )

        except Exception:
            return "no-url-found"

    def url_to_textunits(self, url: str, tu_ids: list[str]) -> str:
        """Map a URL back to its text chunks content from the given TextUnit IDs."""
        url_text_chunks = []

        for tu_uuid in tu_ids:
            try:
                # Check if this text unit belongs to the given URL
                tu_url = self.textunit_to_url(tu_uuid)

                if tu_url == url:
                    # Get the text content of this text unit using proper pandas indexing
                    tu_mask = (
                        self._bundle["text_units"]["human_readable_id"]  # type: ignore
                        == int(tu_uuid) + 1
                    )
                    if tu_mask.any():  # Use .any() to avoid ambiguous truth value
                        text_content = (
                            self._bundle["text_units"].loc[tu_mask, "text"].iloc[0]  # type: ignore
                        )
                        url_text_chunks.append(str(text_content))
            except (IndexError, ValueError, KeyError):
                # Skip this text unit if there's an error
                continue

        return " ".join(url_text_chunks) if url_text_chunks else ""

    def get_url_to_chunks_mapping(
        self, urls: list[str], tu_ids: list[str]
    ) -> dict[str, str]:
        """Create a mapping from URLs to their combined text chunks."""
        url_chunks = {}

        for url in urls:
            try:
                chunks_text = self.url_to_textunits(url, tu_ids)
                if chunks_text.strip():  # Only include URLs with actual content
                    url_chunks[url] = chunks_text
            except Exception:
                # Skip URLs that cause errors
                continue

        return url_chunks

    async def _run_local_with_history(
        self, query: str, user: User, response_type: str
    ) -> tuple[str, dict, list[str], Any]:
        """Run enhanced GraphRAG search combining graph knowledge with AccGPT text retrieval."""
        # Create or get conversation history for this user
        conversation_history = self._get_user_conversation_history(user)

        # Send streaming update if callback is available
        if hasattr(user, "stream_callback") and user.stream_callback:
            user.stream_callback(
                {
                    "type": "graphrag_search",
                    "message": f"   🕸️ GraphRAG: {query[:50]}{'...' if len(query) > 50 else ''}",  # noqa: PLR2004
                    "stage": "graphrag_execution",
                    "query": query,
                }
            )

        # Add current user query to GraphRAG history
        conversation_history.add_turn(role=ConversationRole.USER, content=query)
        ctx: dict = {}
        cb = NoopQueryCallbacks()
        cb.on_context = lambda context: ctx.update(context)

        eng = get_local_search_engine(
            config=self._gr_config,
            reports=self._local_cached["reports"],
            text_units=self._local_cached["text_units"],
            entities=self._local_cached["entities"],
            relationships=self._local_cached["relationships"],
            covariates={"claims": self._local_cached["covariates"]},
            description_embedding_store=self._local_cached["emb_store"],
            response_type=response_type,
            system_prompt=self._local_cached["prompt"],
            callbacks=[cb],
        )

        # Build combined context with GraphRAG + AccGPT
        combined_context, urls = await self._build_combined_context(query, user, eng)

        # Use AccGPT's proven LLM infrastructure with combined context
        response_generator = self.accgpt.LLM_handler.evaluate(
            user=user, question=query, context=combined_context
        )

        # Collect streaming response
        full_response = ""
        for response_chunk in response_generator:
            if isinstance(response_chunk, dict):
                full_response += response_chunk.get("response", "")
            else:
                full_response += str(response_chunk)

        return full_response, {}, urls, combined_context

    async def _build_combined_context(
        self, query: str, user: User, eng: Any
    ) -> tuple[str, list[str]]:
        """Build combined context with GraphRAG graph elements and AccGPT text retrieval."""

        # 1. Get GraphRAG graph elements (entities, relationships, community reports)
        context_result = eng.context_builder.build_context(query)
        graph_context = context_result.context_chunks.strip()

        # 2. Get AccGPT superior text retrieval
        accgpt_result = self.accgpt.retrieve(user, query)
        accgpt_context = accgpt_result.get("context", "").strip()
        accgpt_urls = accgpt_result.get("urls", [])

        # 3. Format hybrid context with clear source descriptions
        context_parts = []

        if graph_context:
            context_parts.append(f"""=== KNOWLEDGE GRAPH CONTEXT ===
Source: GraphRAG extracted knowledge graph containing entities, relationships, and community summaries
Purpose: Provides structured domain knowledge and high-level conceptual understanding

{graph_context}""")

        if accgpt_context:
            context_parts.append(f"""=== RETRIEVED DOCUMENTS ===
Source: AccGPT advanced retrieval system with embedding similarity and cross-encoder reranking
Purpose: Provides specific textual evidence and detailed information from CERN documentation

{accgpt_context}""")

        # Combine contexts
        if context_parts:
            combined_context = "\n\n".join(context_parts)
        else:
            combined_context = "No relevant context found from either graph knowledge or document retrieval."

        return combined_context, accgpt_urls

    def _get_user_conversation_history(self, user: User) -> ConversationHistory:
        """Create fresh conversation history from current user's chat history."""
        # Always create fresh conversation history (no persistent storage)
        conversation_history = ConversationHistory()

        # Populate with current request's chat history from UI
        min_length = min(len(user.chat_history["Q"]), len(user.chat_history["A"]))
        for i in range(min_length):
            conversation_history.add_turn(
                role=ConversationRole.USER, content=user.chat_history["Q"][i]
            )
            conversation_history.add_turn(
                role=ConversationRole.ASSISTANT, content=user.chat_history["A"][i]
            )

        return conversation_history  # Return fresh history, don't store it

    @staticmethod
    def _ensure(p: Path) -> Path:
        if not p.exists():
            msg = f"{p} missing, did you run `graphrag index` and did you pass the correct output directory?"
            raise FileNotFoundError(msg)
        return p

    def _load_parquet_bundle(self, out: Path) -> dict[str, pd.DataFrame | None]:
        return {
            "entities": pd.read_parquet(self._ensure(out / "entities.parquet")),
            "communities": pd.read_parquet(self._ensure(out / "communities.parquet")),
            "community_reports": pd.read_parquet(
                self._ensure(out / "community_reports.parquet")
            ),
            "text_units": pd.read_parquet(self._ensure(out / "text_units.parquet")),
            "relationships": pd.read_parquet(
                self._ensure(out / "relationships.parquet")
            ),
            "documents": pd.read_parquet(self._ensure(out / "documents.parquet")),
            # covariates are optional, so we check if the file exists
            # and return None if it does not
            "covariates": (
                pd.read_parquet(out / "covariates.parquet")
                if (out / "covariates.parquet").exists()
                else None
            ),
        }

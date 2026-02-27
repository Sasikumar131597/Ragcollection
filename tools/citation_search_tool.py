"""Groq-compatible RAG search tool with MESO ID extraction."""

import re

from src.config import Config
from src.utils import format_rag_results
from src.vector_store import VectorStore


def create_citation_search_tool():
    """Create RAG search tool for Groq."""

    vector_store = VectorStore()

    def search_citation_topics(query: str, max_results: int = 5) -> str:
        """Semantic search for citation topics with smart MESO ID extraction."""
        try:
            if vector_store.collection is None:
                vector_store.load_collection()

            # Extract MESO ID if present (e.g. "MESO 26" → filter by "26")
            meso_filter = None
            meso_match = re.search(r"MESO\s*(\d+)", query, re.IGNORECASE)
            if meso_match:
                meso_filter = meso_match.group(1)

            results = vector_store.search(
                query, n_results=max_results, meso_filter=meso_filter
            )

            if not results:
                return f"❌ No relevant citation topics found for query: '{query}'"

            formatted = format_rag_results(results)
            return f"✅ Found {len(results)} relevant topics:\n\n{formatted}"

        except Exception as e:
            return f"❌ Search error: {str(e)}"

    tool_schema = {
        "type": "function",
        "function": {
            "name": "search_citation_topics",
            "description": "Search Citation Topic metadata. Automatically detects MESO IDs (e.g. 'MESO 26') for filtering. Returns MESO/Micro topics with descriptions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language query (e.g. 'diabetes', 'MESO 26', 'what does MESO 26 cover')",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results",
                        "default": Config.MAX_RESULTS,
                    },
                },
                "required": ["query"],
            },
        },
    }

    return tool_schema, search_citation_topics

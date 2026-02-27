"""Groq-compatible list topics tool."""

from src.vector_store import VectorStore


def create_list_topics_tool():
    """Create MESO topic listing tool."""

    vector_store = VectorStore()

    def list_meso_topics(macro_filter: str = None) -> str:
        """List all unique MESO topics."""
        try:
            if vector_store.collection is None:
                vector_store.load_collection()

            topics = vector_store.get_all_meso_topics()

            if macro_filter:
                topics = [
                    t
                    for t in topics
                    if macro_filter.lower() in t.get("macro_label", "").lower()
                ]

            if not topics:
                return f"❌ No MESO topics found" + (
                    f" for '{macro_filter}'" if macro_filter else ""
                )

            grouped = {}
            for t in topics:
                macro = t.get("macro_label", "Unknown")
                grouped.setdefault(macro, []).append(t)

            output = f"📋 Found {len(topics)} MESO topics:\n\n"
            for macro, meso_list in sorted(grouped.items()):
                output += f"📁 {macro}\n"
                for topic in sorted(meso_list, key=lambda x: x.get("meso_id", "")):
                    output += f"  • MESO {topic['meso_id']}: {topic['meso_label']}\n"
                output += "\n"

            return output

        except Exception as e:
            return f"❌ List error: {str(e)}"

    tool_schema = {
        "type": "function",
        "function": {
            "name": "list_meso_topics",
            "description": "List all MESO citation topics, optionally filtered by macro category.",
            "parameters": {
                "type": "object",
                "properties": {
                    "macro_filter": {
                        "type": "string",
                        "description": "Optional macro filter (e.g. 'Clinical Life Sciences')",
                    }
                },
            },
        },
    }

    return tool_schema, list_meso_topics

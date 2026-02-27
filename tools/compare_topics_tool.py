"""Groq-compatible comparison tool."""

from src.vector_store import VectorStore


def create_compare_topics_tool():
    """Create MESO topic comparison tool."""

    vector_store = VectorStore()

    def compare_meso_topics(meso_id_1: str, meso_id_2: str) -> str:
        """Compare two MESO topics side-by-side."""
        try:
            if vector_store.collection is None:
                vector_store.load_collection()

            results_1 = vector_store.search(
                f"MESO {meso_id_1}", n_results=3, meso_filter=meso_id_1
            )
            results_2 = vector_store.search(
                f"MESO {meso_id_2}", n_results=3, meso_filter=meso_id_2
            )

            if not results_1:
                return f"❌ MESO {meso_id_1} not found"
            if not results_2:
                return f"❌ MESO {meso_id_2} not found"

            meta_1 = results_1[0]["metadata"]
            meta_2 = results_2[0]["metadata"]

            output = f"""
🔵 MESO {meso_id_1}: {meta_1["meso_label"]}
   📂 Macro: {meta_1["macro_label"]}
   📊 Micro topics: {len(results_1)}

🟢 MESO {meso_id_2}: {meta_2["meso_label"]}
   📂 Macro: {meta_2["macro_label"]}
   📊 Micro topics: {len(results_2)}

--- Sample Micro Topics ---

🔵 {meso_id_1} Examples:
"""
            for r in results_1[:2]:
                output += f"  • {r['metadata']['micro_label']}\n"

            output += f"\n🟢 {meso_id_2} Examples:\n"
            for r in results_2[:2]:
                output += f"  • {r['metadata']['micro_label']}\n"

            return output

        except Exception as e:
            return f"❌ Comparison error: {str(e)}"

    tool_schema = {
        "type": "function",
        "function": {
            "name": "compare_meso_topics",
            "description": "Compare two MESO topics to understand scope differences.",
            "parameters": {
                "type": "object",
                "properties": {
                    "meso_id_1": {
                        "type": "string",
                        "description": "First MESO ID (e.g. '25')",
                    },
                    "meso_id_2": {
                        "type": "string",
                        "description": "Second MESO ID (e.g. '26')",
                    },
                },
                "required": ["meso_id_1", "meso_id_2"],
            },
        },
    }

    return tool_schema, compare_meso_topics

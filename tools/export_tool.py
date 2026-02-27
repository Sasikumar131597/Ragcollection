"""Groq-compatible export tool."""

import csv
import json
from datetime import datetime
from pathlib import Path


def create_export_tool():
    """Create export tool."""

    def export_results(results_json: str, format_type: str = "json") -> str:
        """Export search results to file."""
        try:
            results = json.loads(results_json)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"citation_export_{timestamp}.{format_type}"
            export_path = Path("exports") / filename
            export_path.parent.mkdir(exist_ok=True)

            if format_type == "json":
                with open(export_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)

            elif format_type == "csv":
                if not results:
                    return "❌ No results to export"

                fieldnames = set()
                for result in results:
                    if "metadata" in result:
                        fieldnames.update(result["metadata"].keys())

                with open(export_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(fieldnames))
                    writer.writeheader()
                    for result in results:
                        row = result.get("metadata", {})
                        writer.writerow({k: row.get(k, "") for k in fieldnames})

            return f"✅ Exported {len(results)} results → {export_path}"

        except Exception as e:
            return f"❌ Export error: {str(e)}"

    tool_schema = {
        "type": "function",
        "function": {
            "name": "export_results",
            "description": "Export search results to JSON/CSV file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "results_json": {
                        "type": "string",
                        "description": "JSON string of results",
                    },
                    "format_type": {
                        "type": "string",
                        "enum": ["json", "csv"],
                        "default": "json",
                    },
                },
                "required": ["results_json"],
            },
        },
    }

    return tool_schema, export_results

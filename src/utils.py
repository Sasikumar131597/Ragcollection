"""Utility functions for Citation Topic RAG."""

import json
from pathlib import Path
from typing import Any, Dict, List


def format_citation_topic(row: Dict[str, Any]) -> str:
    """Format Excel row as readable citation topic text."""
    return f"""MACRO: {row.get("Macro label", "N/A")} (ID: {row.get("macro_id", "N/A")})
MESO: {row.get("Meso label", "N/A")} (ID: {row.get("meso_id", "N/A")})
MICRO: {row.get("NEW Micro label", "N/A")} (ID: {row.get("micro_id", "N/A")})
Longer Label: {row.get("Longer label", "N/A")}

Description:
{row.get("Description", "No description available")}""".strip()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks for embedding."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def format_rag_results(results: List[Dict]) -> str:
    """Format vector search results for LLM context."""
    formatted = f"Found {len(results)} relevant citation topics:\n\n"
    for i, result in enumerate(results, 1):
        meta = result["metadata"]
        formatted += f"=== TOPIC {i} ===\n"
        formatted += f"MESO {meta.get('meso_id')}: {meta.get('meso_label')}\n"
        formatted += f"MICRO {meta.get('micro_id')}: {meta.get('micro_label')}\n\n"
        formatted += f"{result['text'][:800]}...\n\n"
    return formatted


def save_json(data: Any, filepath: Path):
    """Save data as pretty JSON."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: Path) -> Any:
    """Load JSON data."""
    if not filepath.exists():
        return {}
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_text(text: str) -> str:
    """Clean text for embedding."""
    return text.strip().replace("\n\n", "\n").replace("\t", " ").replace("\r", "")

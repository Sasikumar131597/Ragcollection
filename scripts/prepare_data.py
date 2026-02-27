"""One-time: Excel → ChromaDB ingestion."""

#!/usr/bin/env python3
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path

from src.config import Config
from src.data_processor import DataProcessor
from src.vector_store import VectorStore


def main():
    """Ingest Excel → Vector store."""
    Config.validate()

    # Check for Excel file
    excel_path = (
        Config.RAW_DATA_DIR / "CT_Reclustering_2025_25-4-2025_with_description.xlsx"
    )

    if not excel_path.exists():
        print(f"❌ Excel file not found: {excel_path}")
        print(
            "📁 Copy your Excel to: data/raw/CT_Reclustering_2025_25-4-2025_with_description.xlsx"
        )
        return 1

    print("🚀 Preparing Citation Topics RAG...")

    # Process data
    processor = DataProcessor(excel_path)
    documents = processor.create_documents()
    meso_summary = processor.get_meso_summary()

    print(f"📊 {len(documents)} documents from {len(meso_summary)} MESO topics")

    # Build vector store
    vector_store = VectorStore()
    vector_store.create_collection(documents)

    print("\n🎉 RAG READY!")
    print(f"✅ Vector store: {Config.CHROMA_PERSIST_DIR}")
    print(f"✅ Collection: {Config.COLLECTION_NAME}")
    print("\n📋 Next: streamlit run app.py")

    return 0


if __name__ == "__main__":
    exit(main())

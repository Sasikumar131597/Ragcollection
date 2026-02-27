"""Process Excel → RAG documents."""

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.config import Config
from src.utils import chunk_text, format_citation_topic


class DataProcessor:
    """Excel → Vector store documents."""

    def __init__(self, excel_path: Path):
        self.excel_path = excel_path
        self.df = None

    def load_excel(self) -> pd.DataFrame:
        """Load Citation Topics Excel."""
        print(f"📊 Loading {self.excel_path}...")
        self.df = pd.read_excel(self.excel_path)
        print(f"✅ Loaded {len(self.df)} rows, {len(self.df.columns)} columns")
        print(f"Columns: {list(self.df.columns)}")
        return self.df

    def create_documents(self) -> List[Dict[str, Any]]:
        """Each Micro topic = 1 document with full context."""
        if self.df is None:
            self.load_excel()

        documents = []
        for idx, row in self.df.iterrows():
            doc_text = format_citation_topic(row.to_dict())

            # ALSO fix metadata creation (around line 45):
            metadata = {
                "macro_id": str(row.get("macro_id", "")),
                "macro_label": str(row.get("Macro label", "")),
                "meso_id": str(row.get("meso_id", "")),  # ← CHANGED: 'meso_id'
                "meso_label": str(row.get("Meso label", "")),
                "micro_id": str(row.get("micro_id", "")),
                "micro_label": str(row.get("NEW Micro label", "")),
                "longer_label": str(row.get("Longer label", "")),
                "row_index": int(idx),
            }

            # Chunk if too long
            chunks = chunk_text(doc_text, Config.CHUNK_SIZE, Config.CHUNK_OVERLAP)
            for i, chunk in enumerate(chunks):
                doc_id = f"micro_{metadata['micro_id']}_{i}"
                documents.append({"id": doc_id, "text": chunk, "metadata": metadata})

        print(f"✅ Created {len(documents)} documents")
        return documents

    # Replace get_meso_summary method (around line 60):
    def get_meso_summary(self) -> Dict[str, int]:
        """Get MESO topic counts."""
        if self.df is None:
            self.load_excel()
        meso_counts = (
            self.df["meso_id"].value_counts().to_dict()
        )  # ← CHANGED: 'meso_id'
        print(f"📈 {len(meso_counts)} unique MESO topics")
        return meso_counts

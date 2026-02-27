"""ChromaDB vector store with MESO/Micro filtering."""

import os
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

from src.config import Config
from src.embeddings import get_embedding_model


class VectorStore:
    """Citation Topics vector database."""

    def __init__(self):
        self.persist_dir = Config.CHROMA_PERSIST_DIR
        self.collection_name = Config.COLLECTION_NAME
        self.embedding_model = get_embedding_model()

        os.makedirs(self.persist_dir, exist_ok=True)

        self.client = chromadb.Client(
            Settings(persist_directory=self.persist_dir, anonymized_telemetry=False)
        )
        self.collection = None

    def create_collection(self, documents: List[Dict[str, Any]]):
        """Build collection from documents."""
        print(f"🗑️  Clearing {self.collection_name}...")
        try:
            self.client.delete_collection(self.collection_name)
        except:
            pass

        self.collection = self.client.create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

        # Batch insert
        ids, texts, metadatas, embeddings = [], [], [], []
        batch_size = 100

        print(f"📦 Adding {len(documents)} documents...")
        for doc in documents:
            ids.append(doc["id"])
            texts.append(doc["text"])
            metadatas.append(doc["metadata"])

            if len(ids) >= batch_size:
                embeddings.extend(self.embedding_model.encode(texts))
                self.collection.add(
                    ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas
                )
                print(f"  Added batch {len(ids)}")
                ids, texts, metadatas, embeddings = [], [], [], []

        # Final batch
        if ids:
            embeddings.extend(self.embedding_model.encode(texts))
            self.collection.add(
                ids=ids,
                embeddings=embeddings[-len(ids) :],
                documents=texts,
                metadatas=metadatas,
            )

        print(f"✅ Collection ready: {self.collection.count()} docs")

    def load_collection(self):
        """Load existing collection."""
        self.collection = self.client.get_or_create_collection(self.collection_name)
        print(f"✅ Loaded: {self.collection.count()} docs")

    def search(
        self, query: str, n_results: int = 5, meso_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Semantic search with optional MESO filter."""
        if self.collection is None:
            self.load_collection()

        where_filter = {}
        if meso_filter:
            where_filter["meso_id"] = meso_filter

        results = self.collection.query(
            query_embeddings=[self.embedding_model.encode_single(query)],
            n_results=n_results,
            where=where_filter if where_filter else None,
        )

        # Format results
        formatted = []
        for i in range(len(results["ids"][0])):
            formatted.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": float(results["distances"][0][i]),
                }
            )
        return formatted

    def get_all_meso_topics(self) -> List[Dict[str, str]]:
        """List unique MESO topics."""
        if self.collection is None:
            self.load_collection()

        all_docs = self.collection.get(include=["metadatas"])
        meso_set = {}

        for meta in all_docs["metadatas"]:
            meso_id = meta.get("meso_id")
            if meso_id and meso_id not in meso_set:
                meso_set[meso_id] = {
                    "meso_id": meso_id,
                    "meso_label": meta.get("meso_label"),
                    "macro_id": meta.get("macro_id"),
                    "macro_label": meta.get("macro_label"),
                }
        return list(meso_set.values())

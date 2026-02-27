"""Fast local embeddings with sentence-transformers."""

from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np
from src.config import Config


class EmbeddingModel:
    """High-speed embedding generation."""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or Config.EMBEDDING_MODEL
        print(f"🔄 Loading {self.model_name}...")
        self.model = SentenceTransformer(self.model_name, device='cpu')
        print(f"✅ Embedding model ready (dim: {self.model.get_sentence_embedding_dimension()})")
    
    def encode(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        """Batch encode texts → embeddings."""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 10,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embeddings.tolist()
    
    def encode_single(self, text: str) -> List[float]:
        """Single text → embedding."""
        embedding = self.model.encode([text], show_progress_bar=False, normalize_embeddings=True)
        return embedding[0].tolist()
    
    @property
    def embedding_dim(self) -> int:
        """Embedding dimension."""
        return self.model.get_sentence_embedding_dimension()


# Global singleton for speed
_embedding_model = None


def get_embedding_model() -> EmbeddingModel:
    """Get global embedding model (lazy init)."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingModel()
    return _embedding_model


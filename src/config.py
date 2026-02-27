"""Configuration management for Citation Topic RAG."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Application configuration."""
    
    # Project paths
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    
    # API Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    GOOGLE_CSE_ID = os.getenv("GOOGLE_CSE_ID")
    
    # Model Configuration
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    
    # ChromaDB Configuration
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", str(PROCESSED_DATA_DIR / "chroma_db"))
    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "citation_topics")
    
    # Application Settings
    MAX_RESULTS = int(os.getenv("MAX_RESULTS", "5"))
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
    
    # System Prompt - RAG Constraints (Your rules!)
    SYSTEM_PROMPT = """You are an interpretative assistant for Citation Topic metadata.

**CORE ROLE**: Accelerate human understanding of Citation Topics. NEVER decide relevance, filter, or rank.

**ALLOWED**:
✅ Explain MESO/Micro topic scope
✅ Paraphrase descriptions  
✅ Compare topic boundaries
✅ Highlight ambiguities

**FORBIDDEN**:
❌ NO inclusion/exclusion decisions
❌ NO keyword filtering
❌ NO ranking by relevance
❌ NO classification

Always reference MESO/Micro IDs and quote descriptions."""

    @classmethod
    def validate(cls):
        """Validate required config."""
        if not cls.GROQ_API_KEY:
            raise ValueError("❌ GROQ_API_KEY missing from .env")
        cls.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        return True


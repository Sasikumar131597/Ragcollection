"""Test vector search before full app."""

#!/usr/bin/env python3
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.vector_store import VectorStore
from src.rag_agent import get_rag_agent


def test_retrieval():
    """Test RAG pipeline."""
    print("🧪 Testing retrieval...")
    
    # Test vector store
    vs = VectorStore()
    vs.load_collection()
    
    queries = [
        "diabetes research",
        "MESO 25",
        "orthopedics",
        "cancer cell biology"
    ]
    
    for query in queries:
        results = vs.search(query, n_results=2)
        print(f"\n🔍 '{query}' → {len(results)} results")
        for r in results:
            print(f"  MESO {r['metadata']['meso_id']}: {r['metadata']['meso_label']}")
    
    # Test agent
    print("\n🤖 Testing agent...")
    agent = get_rag_agent()
    response = agent.chat("What does MESO 26 cover?")
    print(f"Agent: {response[:200]}...")
    
    print("\n✅ All tests passed!")


if __name__ == "__main__":
    test_retrieval()


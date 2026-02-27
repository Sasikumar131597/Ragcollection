"""Streamlit RAG frontend with session memory."""

import streamlit as st
from src.config import Config
from src.rag_agent import get_rag_agent
from src.vector_store import VectorStore
import os

st.set_page_config(
    page_title="Citation Topic RAG",
    page_icon="🔬",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent" not in st.session_state:
    st.session_state.agent = get_rag_agent()

Config.validate()

# Header
st.title("🔬 Citation Topic RAG Assistant")
st.markdown("**Interpret MESO/Micro topics** (no filtering/decisions)")

# Sidebar
with st.sidebar:
    st.header("🛠️ Tools")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📋 List MESO Topics"):
            st.session_state.messages.append({"role": "user", "content": "List all MESO topics"})
            st.rerun()
    with col2:
        if st.button("🔍 Test Search"):
            st.session_state.messages.append({"role": "user", "content": "diabetes research topics"})
            st.rerun()
    
    st.header("📊 Stats")
    try:
        vs = VectorStore()
        vs.load_collection()
        st.metric("Documents", vs.collection.count())
        st.success("✅ Vector store ready")
    except:
        st.warning("⚠️ Run `python scripts/prepare_data.py` first")

# Chat interface
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask about MESO/Micro topics..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.agent.chat(prompt, st.session_state.messages[:-1])
        st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

# Instructions
with st.expander("📖 How to use"):
    st.markdown("""
    **✅ Good queries:**
    - "What does MESO 25 cover?"
    - "Explain diabetes topics (MESO 26)"
    - "Compare MESO 23 vs MESO 34"
    - "Scope of orthopedics research"
    
    **🚫 Don't ask:**
    - "Which topics are relevant?"
    - "Filter diabetes papers"
    - "Rank by importance"
    
    **Tools available:**
    - 🔍 Semantic search
    - 📋 List all MESO topics  
    - ⚖️ Compare topics
    - 💾 Export results
    """)

# Footer
st.markdown("---")
st.markdown("*Powered by Groq + ChromaDB + sentence-transformers*")


import streamlit as st
import os
import sys
import pickle
from pathlib import Path
import networkx as nx
import faiss
from sentence_transformers import SentenceTransformer

# Import from your existing script
from query import build_graph_and_index, retrieve_top_nodes, expand_subgraph, assemble_prompt, run_local_llm

GRAPH_PICKLE = Path("data/graph.gpickle")
NODE_REFS = Path("data/node_refs.pkl")
FAISS_INDEX = Path("data/graph_faiss.index")


st.set_page_config(page_title="Grape Knowledge Graph Assistant", page_icon="", layout="wide")

st.title(" Grapes Knowledge Assistant")
st.markdown("Ask questions related to **pests, weather, and crop advisories** using your local LLM (Ollama).")

# Sidebar
st.sidebar.header(" Actions")

if st.sidebar.button("Build Knowledge Graph"):
    with st.spinner("Building graph and embeddings..."):
        build_graph_and_index()
    st.sidebar.success(" Graph & FAISS index built successfully.")

# Query input
query = st.text_input(" Enter your question", placeholder="e.g., Which pest occurs in high humidity?")

if st.button("Get Answer"):
    if not GRAPH_PICKLE.exists():
        st.error("Graph not built yet. Click 'Build Knowledge Graph' first.")
    elif not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            with open(GRAPH_PICKLE, "rb") as f:
                G = pickle.load(f)
            
            hits = retrieve_top_nodes(query)
            expanded = expand_subgraph([h["node"] for h in hits], G)
            prompt = assemble_prompt(query, hits, expanded, G)
            answer = run_local_llm(prompt)
        

        st.subheader(" Answer")
        st.markdown(answer)

st.markdown("---")
st.caption("Powered by Ollama + FAISS + SentenceTransformers + Streamlit")

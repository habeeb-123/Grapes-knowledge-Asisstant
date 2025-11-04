
import json
from pathlib import Path
import networkx as nx
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import sys
import requests
 
DATA_DIR = Path("data")
print("Using data directory:", DATA_DIR)
 
REL_FILE = Path("/home/syedaiml/new_task_1/data/relations.json")
GRAPH_PICKLE = DATA_DIR / "graph.gpickle"
NODE_REFS = DATA_DIR / "node_refs.pkl"
FAISS_INDEX = DATA_DIR / "graph_faiss.index"
 
EMB_MODEL = "all-MiniLM-L6-v2"  
LOCAL_LLM_MODEL = "llama3.1"      
 
 
# -----------------------------
# LLM CALL (Ollama)
# -----------------------------
# ==========================================
# LLM CALL (Ollama Local API)
# ==========================================
def run_local_llm(prompt):
    import requests

    url = "http://localhost:11434/api/generate"  # Ollama local API
    payload = {
        "model": "llama3.1",  # change if you use another model
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()
    except Exception as e:
        print(f"⚠️ LLM request failed: {e}")
        return "LLM request failed."


 
# -----------------------------
# BUILD GRAPH + EMBEDDINGS
# -----------------------------
def build_graph_and_index():
    assert REL_FILE.exists(), "relations.json missing. Run extraction first."
 
    relations = json.loads(REL_FILE.read_text(encoding="utf8"))
    G = nx.DiGraph()
 
    for r in relations:
        s = (r.get("subject") or "").strip()
        o = (r.get("object") or "").strip()
        src = r.get("source")
        if not s or not o:
            continue
 
        if not G.has_node(s):
            G.add_node(s, examples=[])
        G.nodes[s]["examples"].append(src)
 
        if not G.has_node(o):
            G.add_node(o, examples=[])
        G.nodes[o]["examples"].append(src)
 
        G.add_edge(s, o, relation=r.get("relation", "related_to"))
 
    print("Graph:", G.number_of_nodes(), "nodes /", G.number_of_edges(), "edges")
 
    node_docs = []
    for n in G.nodes():
        exs = G.nodes[n].get("examples", [])[:4]
        outs = list(G.successors(n))[:6]
        ins = list(G.predecessors(n))[:6]
        text = f"Node: {n}\nExamples: {exs}\nOutNeighbors: {outs}\nInNeighbors: {ins}"
        node_docs.append({"node": n, "text": text})
 
    model = SentenceTransformer(EMB_MODEL)
    emb = model.encode([d["text"] for d in node_docs], show_progress_bar=True).astype("float32")
    index = faiss.IndexFlatL2(emb.shape[1])
    index.add(emb)
 
    faiss.write_index(index, str(FAISS_INDEX))
    import pickle
    with open(GRAPH_PICKLE, "wb") as f:
        pickle.dump(G, f)

    with open(NODE_REFS, "wb") as f:
        pickle.dump(node_docs, f)
 
    print(" Graph + FAISS index built and saved.")
 
 
# -----------------------------
# QUERY PIPELINE
# -----------------------------
def retrieve_top_nodes(query, top_k=6):
    with open(NODE_REFS, "rb") as f:
        node_docs = pickle.load(f)
    index = faiss.read_index(str(FAISS_INDEX))
    model = SentenceTransformer(EMB_MODEL)
    q_emb = model.encode([query]).astype("float32")
    D, I = index.search(q_emb, top_k)
    return [node_docs[i] for i in I[0]]
 
 
def expand_subgraph(seed_nodes, G, depth=1, limit=30):
    result = set(seed_nodes)
    for _ in range(depth):
        new = set()
        for n in list(result):
            new.update(list(G.successors(n)))
            new.update(list(G.predecessors(n)))
        result.update(new)
        if len(result) > limit:
            break
    return list(result)[:limit]
 
 
def assemble_prompt(query, hits, expanded, G):
    parts = [
        "You are an agricultural advisory assistant specializing in grape cultivation.",
        "Use the context below as your primary reference, but you are allowed to infer missing details from general viticulture best practices.",
        "Do NOT say the information is missing.",
        "Always provide a clear, helpful advisory answer in simple bullet points suitable for farmers.",
        "\nTop relevant snippets:"
    ]
    for h in hits:
        parts.append(f"- {h['text']}")
 
    parts.append("\nExpanded related nodes:")
    for n in expanded:
        parts.append(f"- {n}")
 
    parts.append(f"\nQuestion: {query}\nAnswer:")
    return "\n".join(parts)
 
 
def query_and_answer(query, use_llm=True):
    import pickle
    with open(GRAPH_PICKLE, "rb") as f:
        G = pickle.load(f)  

 
    hits = retrieve_top_nodes(query)
    expanded = expand_subgraph([h["node"] for h in hits], G)
 
    prompt = assemble_prompt(query, hits, expanded, G)
 
    print("\n=== PROMPT ===\n")
    print(prompt[:3000])
    print("\n=== END PROMPT ===\n")
 
    if use_llm:
        answer = run_local_llm(prompt)
        print("\n=== LLM ANSWER ===\n")
        print(answer)
        return answer
    else:
        return prompt
 
 
# -----------------------------
# CLI ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python grapes_build_index_and_query.py build")
        print("     | python grapes_build_index_and_query.py query \"text\" [--llm]")
        sys.exit()
 
    cmd = sys.argv[1]
 
    if cmd == "build":
        build_graph_and_index()
    elif cmd == "query":
        q = sys.argv[2]
        use_llm = "--llm" in sys.argv
        query_and_answer(q, use_llm=use_llm)
    else:
        print("Unknown command.")
 
 

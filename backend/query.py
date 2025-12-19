import chromadb
from sentence_transformers import SentenceTransformer
from langchain_community.llms import Ollama
import torch
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
chroma_dir = os.path.join(BASE_DIR, "chroma-db")
device = "cuda" if torch.cuda.is_available() else "cpu"
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

client = chromadb.PersistentClient(
    path=chroma_dir
)
collection = client.get_collection("rag_collection")

def retrieve(query, k=5):
    q_embed = embedder.encode(["query: " + query], normalize_embeddings=True)
    results = collection.query(
    query_texts=[query],
    n_results=k
)
    documents = results["documents"][0]
    metadata = results["metadatas"][0]
    return documents, metadata

def build_prompt(query, documents):
    context = "\n\n".join(documents)
    return f"""
You are a Manufacturing Safety & Compliance expert.
ONLY use the context below to answer.

Context:
{context}

Question:
{query}

If answer is NOT in context, say: "Information not found in provided documents."

Include document name and page numbers in citations.
"""

def run_llm(prompt):
    llm = Ollama(model="llama3")
    return llm.invoke(prompt)

def generate_answer(query):
    docs, meta = retrieve(query)
    prompt = build_prompt(query, docs)
    response = run_llm(prompt)
    return {
        "answer": response,
        "sources": meta
    }

if __name__ == "__main__":
    q = "What is Architecture Overview?"
    print(generate_answer("query: " + q))

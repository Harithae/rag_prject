import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import torch

# DATA_DIR = "../data/pdfs"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data", "pdfs")
device = "cuda" if torch.cuda.is_available() else "cpu"
chroma_dir = os.path.join(BASE_DIR, "chroma-db")

def load_documents():
    docs = []
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    for file in os.listdir(DATA_DIR):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(DATA_DIR, file))
            docs.extend(loader.load())            
    return docs

def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=120
    )   
    return splitter.split_documents(docs)

def embed_chunks(chunks):
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    texts = [ "passage: " + chunk.page_content for chunk in chunks]
    embeddings = model.encode(texts, batch_size=32,  
                                show_progress_bar=True, 
                                normalize_embeddings=True)
    ids = [str(i) for i in range(len(texts))]
    metadata=[
        {
            "source": chunk.metadata.get("source"),
            "page": chunk.metadata.get("page")
        }
        for chunk in chunks
    ]
    print("embed chunks")
    return texts, embeddings, metadata, ids

def save_to_chroma(texts, embeddings, metadata, ids):
    if not os.path.exists(chroma_dir):
        raise FileNotFoundError(f"Chroma directory not found: {DATA_DIR}")
    
    client = chromadb.PersistentClient(
        path=chroma_dir
    )
    col = client.get_or_create_collection("rag_collection", metadata={"hnsw:space": "cosine"})
    col.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadata,
        ids=ids        
    )

if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} pages from documents")
    chunks = split_documents(docs)    
    print(f"Total chunks: {len(chunks)}") 
    texts, emb, meta, ids = embed_chunks(chunks)
    print("Embeddings generated:", emb.shape)
    save_to_chroma(texts, emb, meta, ids)
    print("Ingestion completed.")

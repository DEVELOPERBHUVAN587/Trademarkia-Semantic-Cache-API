import faiss
import numpy as np
import os

class VectorStore:
    def __init__(self, dimension=384):
        # Using Inner Product (IP). When vectors are L2 normalized, IP = Cosine Similarity
        self.index = faiss.IndexFlatIP(dimension)
        
    def add_embeddings(self, embeddings):
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        
    def search(self, query_embedding, k=1):
        query_emb_copy = query_embedding.copy()
        faiss.normalize_L2(query_emb_copy)
        distances, indices = self.index.search(query_emb_copy, k)
        return distances, indices

    def save(self, filepath):
        print(f"Saving FAISS index to {filepath}...")
        faiss.write_index(self.index, filepath)

    def load(self, filepath):
        if os.path.exists(filepath):
            print(f"Loading FAISS index from {filepath}...")
            self.index = faiss.read_index(filepath)
            return True
        return False
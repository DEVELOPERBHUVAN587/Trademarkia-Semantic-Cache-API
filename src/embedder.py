from sentence_transformers import SentenceTransformer
import faiss
"""
VECTOR STORE & EMBEDDING JUSTIFICATION:
- Embedder: I chose 'all-MiniLM-L6-v2'. It produces 384-dimensional vectors, which is highly 
  efficient for memory compared to 768d models (like BERT), while retaining excellent semantic 
  accuracy for forum-length text.
- Vector Database: I chose FAISS IndexFlatIP (Inner Product). Because I L2-normalize the 
  embeddings before insertion, the Inner Product mathematically equals Cosine Similarity. 
  For a dataset of ~20,000 documents, an exact search (Flat) is easily held in RAM and 
  guarantees 100% recall without the overhead of an approximated index (like HNSW).
"""
class TextEmbedder:
    def __init__(self):
        print("Loading SentenceTransformer model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
    def encode(self, texts):
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        # Normalize vectors so the FAISS Inner Product correctly acts as Cosine Similarity
        faiss.normalize_L2(embeddings)
        return embeddings
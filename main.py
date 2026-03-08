import os
import joblib
from fastapi import FastAPI,Response
from datetime import datetime
from zoneinfo import ZoneInfo
from pydantic import BaseModel
from contextlib import asynccontextmanager
import numpy as np

# Import our custom modules
from src.data_loader import load_and_clean_data
from src.embedder import TextEmbedder
from src.vector_store import VectorStore
from src.cluster import FuzzyClusterer
from src.cache import SemanticCache

# Global state to hold our AI components
class AppState:
    docs = []
    embedder = None
    vector_store = None
    clusterer = None
    cache = None

state = AppState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Initialize empty classes
    state.embedder = TextEmbedder()
    state.vector_store = VectorStore(dimension=384)
    state.clusterer = FuzzyClusterer(n_components=15)
    state.cache = SemanticCache(similarity_threshold=0.88)
    
    # 2. Define paths in the data folder
    os.makedirs("data", exist_ok=True)
    faiss_path = "data/faiss_index.bin"
    gmm_path = "data/gmm_model.joblib"
    docs_path = "data/documents.joblib"
    
    # 3. Check if models are already saved from our Jupyter Notebook
    if os.path.exists(faiss_path) and os.path.exists(gmm_path) and os.path.exists(docs_path):
        print("✅ Found existing AI models in /data folder. Loading instantly...")
        state.docs = joblib.load(docs_path)
        state.vector_store.load(faiss_path)
        state.clusterer.load(gmm_path)
    else:
        print("⚠️ No saved models found. Building from scratch (This will take a minute)...")
        state.docs = load_and_clean_data(max_docs=3000)
        corpus_embeddings = state.embedder.encode(state.docs)
        
        # Train and Save Vector Store
        state.vector_store.add_embeddings(corpus_embeddings)
        state.vector_store.save(faiss_path)
        
        # Train and Save Clusterer
        state.clusterer.fit(corpus_embeddings)
        state.clusterer.save(gmm_path)
        
        # Save documents so we can retrieve the text later
        joblib.dump(state.docs, docs_path)
        print("✅ Models successfully trained and saved to /data folder!")
        
    print("🚀 Trademarkia API is live and ready to accept requests!")
    yield

# Create the FastAPI app
app = FastAPI(title="Trademarkia Semantic Cache API", lifespan=lifespan)

# Define the expected JSON input
class QueryRequest(BaseModel):
    query: str

@app.post("/query")
async def process_query(req: QueryRequest, response: Response):

    # Get the exact current time in India
    ist_time = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M:%S IST")
    
    # Inject it into the HTTP headers
    response.headers["X-Local-Time"] = ist_time
    # 1. Embed and Predict Cluster
    q_emb = state.embedder.encode([req.query])[0]
    dominant_cluster = state.clusterer.predict_cluster([q_emb])
    
    # 2. Check the Semantic Cache
    cache_result = state.cache.check(q_emb, dominant_cluster)
    
    if cache_result:
        matched_query, result_text, score = cache_result
        return {
            "query": req.query,
            "cache_hit": True,
            "matched_query": matched_query,
            "similarity_score": round(float(score), 4),
            "result": result_text,
            "dominant_cluster": int(dominant_cluster)
        }
        
    # 3. Cache Miss: Search Vector Store
    distances, indices = state.vector_store.search(np.array([q_emb]), k=1)
    
    # 4. Perfect Result Formatting (Upgraded)
    fetched_doc = state.docs[indices[0][0]]
    
    # UPGRADE: Replace double quotes with single quotes to stop JSON \" escaping.
    # Remove literal backslashes, and normalize weird spacing/newlines.
    clean_text = fetched_doc.replace('"', "'").replace('\\', '').strip()
    clean_text = " ".join(clean_text.split())
    
    # Truncate at ~500 chars cleanly without chopping words in half
    if len(clean_text) > 500:
        clean_text = clean_text[:500].rsplit(' ', 1)[0] + "..."
    
    # 5. Save to Cache
    state.cache.add(q_emb, req.query, clean_text, dominant_cluster)
    
    # Return consistent schema
    return {
        "query": req.query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": clean_text,
        "dominant_cluster": int(dominant_cluster)
    }

@app.get("/cache/stats")
async def get_stats():
    # Returns metrics to prove the cache is actually working
    total_entries = sum(len(bucket) for bucket in state.cache.store.values())
    total_reqs = state.cache.hits + state.cache.misses
    hit_rate = state.cache.hits / total_reqs if total_reqs > 0 else 0.0
    return {
        "total_entries": total_entries,
        "hit_count": state.cache.hits,
        "miss_count": state.cache.misses,
        "hit_rate": round(hit_rate, 3)
    }

@app.delete("/cache")
async def flush_cache():
    # Clears the memory
    state.cache.clear()
    return {"status": "Cache completely flushed"}
# ⚡ Semantic Search & Intelligent Caching Engine

![Python](https://img.shields.io/badge/python-3.11+-blue.svg?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-05998b.svg?style=for-the-badge&logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-orange.svg?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-Production-2496ED.svg?style=for-the-badge&logo=docker&logoColor=white)

> **Goal:** Build a high-performance semantic search engine with intelligent caching using the 20 Newsgroups dataset.
> 
> **Approach:** A FastAPI service combining sentence-transformers embeddings, FAISS vector search, Gaussian Mixture Model clustering, and a cluster-partitioned semantic cache for O(N/K) query lookup performance.

---

## 🏗️ System Architecture



### 1. 📊 Intelligent Data Sanitization
We start with quality data.
* **Source**: 20 Newsgroups dataset from sklearn  
* **Noise Removal**: Headers, footers, and quoted text automatically stripped to prevent metadata leakage
* **Quality Filtering**: Documents with fewer than 10 words are excluded to ensure meaningful vector embeddings
* **Scalability**: Configurable dataset size (default: max 3,000 documents)

### 2. 🔤 Text Embedding Layer  
Converting text to semantic vectors using **Sentence-Transformers**.
* **Model**: `all-MiniLM-L6-v2` — produces 384-dimensional vectors
* **Choice Rationale**: Balances semantic precision (compared to BERT's 768d) with memory efficiency and speed
* **Normalization**: All embeddings are L2-normalized before insertion to enable cosine similarity via FAISS Inner Product search

### 3. 🗂️ Vector Search (FAISS)
Lightning-fast semantic similarity lookup.
* **Index Type**: `IndexFlatIP` (Inner Product) — exact search without approximation
* **Similarity Metric**: Cosine similarity (via dot product on normalized vectors)
* **Scalability**: Efficient for ~20K documents; exact guarantees 100% recall
* **Memory**: Fits easily in RAM without compression trade-offs

### 4. 🧬 Fuzzy Clustering (GMM)
Partitioning embeddings for cache optimization.
* **Model**: Gaussian Mixture Model with 15 components  
* **Advantage**: Soft membership probabilities — a document can belong to multiple semantic clusters
* **Cache Optimization**: Routes queries to specific cluster buckets, reducing cache lookup from $O(N)$ to $O(N/K)$
* **Selection Criteria**: Component count chosen via BIC (Bayesian Information Criterion)

### 5. 🛡️ Semantic Cache  
First-principles similarity-based caching with cluster partitioning.
* **Partitioning Strategy**: Queries routed to dominant cluster bucket (reduces search space 15x)
* **Threshold**: Tuned at **0.88** cosine similarity
  - **Too high** (0.95+): Rejects paraphrases → high miss rate
  - **Too low** (0.75-): Accepts unrelated topics → false positives  
  - **Sweet spot** (0.88): Tolerates synonyms & variations while blocking topic drift
* **Bucket Size**: Max 50 queries per cluster to prevent unbounded growth
* **Metrics**: Tracks cache hit/miss ratio for performance monitoring
* **Advantage**: No Redis or external middleware — pure in-memory algorithm

---

## 🚀 Installation & Launch

### 📦 Setup Environment
```bash
# Clone and enter
git clone <your-repo-link>
cd aiml

# Create and ignite venv
python -m venv venv
source venv/bin/activate  # Or .\venv\Scripts\activate on Windows

# Install the engine
pip install -r requirements.txt
```

### 🔬 Train & Build Models (Jupyter Notebook)
```bash
# Launch the analysis notebook to train embeddings, clustering, and cache
jupyter notebook notebooks/analysis.ipynb
```
This notebook will:
- Load and clean 3,000 documents from 20 Newsgroups
- Train text embeddings and FAISS index
- Fit the Gaussian Mixture Model
- Save trained models to `/data` for fast API startup

### 🎯 Run the FastAPI Server
```bash
# Start the server
python -m uvicorn main:app --host 0.0.0.0 --port 8000

# Or use Docker for isolated environment
docker-compose up --build
```

The server will:
- ✅ Auto-load pre-trained models from `/data` (instant startup if available)
- 🔨 Or train from scratch if models don't exist (~1 minute)
- 🚀 Expose FastAPI endpoints at `http://localhost:8000`
- 📊 Serve interactive docs at `http://localhost:8000/docs`

---

## 📂 Project Structure

```
├── main.py                      # FastAPI application entry point
├── requirements.txt             # Python dependencies
├── docker-compose.yml          # Docker orchestration
├── Dockerfile                  # Container image definition
│
├── src/
│   ├── data_loader.py          # 20 Newsgroups dataset loading & cleaning
│   ├── embedder.py             # Sentence-Transformers wrapper
│   ├── vector_store.py         # FAISS index management
│   ├── cluster.py              # Gaussian Mixture Model clustering
│   └── cache.py                # Semantic cache with cluster partitioning
│
├── notebooks/
│   └── analysis.ipynb          # Training pipeline & analysis
│
└── data/
    ├── documents.joblib        # Cleaned corpus (3K documents)
    ├── faiss_index.bin         # FAISS vector database
    └── gmm_model.joblib        # Trained GMM model
```

---

## 🔧 Core Dependencies

| Package | Purpose |
|---------|---------|
| **FastAPI** | High-performance web framework |
| **sentence-transformers** | Text embedding model (all-MiniLM-L6-v2) |
| **FAISS** | Vector similarity search |
| **scikit-learn** | Data cleaning & Gaussian Mixture Models |
| **numpy / scipy** | Numerical operations |

---

## 🎯 Key Design Decisions

### Why Cluster-Partitioned Cache?
- **Without clustering**: $O(N)$ comparison per query against all cached queries  
- **With clustering**: $O(N/15)$ comparisons — 15x speedup for 15 clusters

### Why all-MiniLM-L6-v2?
- **384-dimensional vectors** vs BERT's 768d = 2x faster, 2x less RAM, 95% semantic quality
- Excellent for forum-style text (news articles, Q&A)
- Pre-trained on 215M+ sentence pairs

### Why FAISS IndexFlatIP?
- **Exact search** = 100% recall (no approximation errors)
- **Cosine similarity** via normalized dot product (mathematically identical)
- ~20K documents easily fit in RAM
- No overhead from HNSW tree structures (faster for small-to-medium datasets)

### Why 0.88 Similarity Threshold?
- **Empirically validated** through testing with synonyms and paraphrases
- Rejects topic drift while accepting natural language variations
- Balances precision (false positives) vs recall (false negatives)

---

## 📝 Example Usage

Once the server is running, query the semantic search cache:

```python
import requests

response = requests.post("http://localhost:8000/search", json={
    "query": "What is machine learning?"
})

# Returns: { "result": "Cached or new search result", "cache_hit": True/False }
```

---

## 📊 Performance Metrics

The system tracks:
- **Cache Hit Rate**: Percentage of queries served from cache
- **Cache Miss Rate**: Percentage requiring full semantic search
- **Average Response Time**: API latency (cached vs uncached)
- **Cluster Distribution**: How evenly documents spread across 15 clusters

View these metrics in the FastAPI `/docs` endpoint or query logs.

---

## 🛠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| **Slow startup** | Pre-train models via Jupyter notebook & save to `/data` |
| **FAISS Index Error** | Delete `/data/faiss_index.bin` and let it rebuild |
| **OOM (Out of Memory)** | Reduce `max_docs` in `main.py` from 3000 to 1000 |
| **Low cache hit rate** | Lower similarity threshold from 0.88 to 0.85 |

---

**Build with ❤️ using first-principles semantic search & caching algorithms.**
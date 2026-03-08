# ⚡ Trademarkia Semantic Search & Cache Engine

![Python](https://img.shields.io/badge/python-3.11+-blue.svg?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-05998b.svg?style=for-the-badge&logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-orange.svg?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Production_Ready-green.svg?style=for-the-badge)

> **Challenge:** Build a lightweight, first-principles semantic search system using the noisy 20 Newsgroups dataset.
> **Solution:** A high-concurrency FastAPI service featuring GMM-based fuzzy clustering and a cluster-partitioned semantic cache.

---

## 🎮 The "Cache-Hit" Mini-Game
*Can you predict if the API will hit the cache?*

1.  **User A asks:** *"Tell me about the NASA moon landing."* 🚀
    * **System:** Cache Miss ❌ (Storing in Cluster 5...)
2.  **User B asks:** *"What is the latest info on lunar missions?"* 🌔
    * **System:** **CACHE HIT!** ✅ (Similarity Score: 0.92)
3.  **User C asks:** *"How do I bake a cake?"* 🍰
    * **System:** Cache Miss ❌ (Routing to Cluster 12...)

---

## 🏗️ System Architecture



### 1. 🧹 Intelligent Data Sanitization
We don't just load data; we refine it. 
* **Automatic Noise Reduction**: Using `sklearn` to strip headers/footers/quotes.
* **Context Filtering**: Removing documents < 10 words to ensure high-density vector embeddings.

### 2. 🧬 Fuzzy Clustering (GMM)
Real-world data doesn't fit in neat boxes.
* **Soft Membership**: Using **Gaussian Mixture Models**, we calculate a probability distribution. A doc about "Space Laws" belongs to both *Space* and *Politics*.
* **Scale Factor**: $K=15$ clusters chosen via BIC (Bayesian Information Criterion) to maximize semantic separation.

### 3. 🛡️ First-Principles Semantic Cache
No Redis. No Middleware. Just pure algorithms.
* **Cluster Partitioning**: We route queries to specific buckets based on their dominant cluster. This transforms a slow $O(N)$ search into a lightning-fast $O(N/K)$ lookup.
* **Tunable Threshold**: Calibrated at **0.88** to balance between "too strict" and "too loose."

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
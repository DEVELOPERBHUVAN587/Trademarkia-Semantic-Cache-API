import numpy as np

"""
SEMANTIC CACHE ARCHITECTURE:
To make cache lookups scalable, the cache is partitioned by the 'dominant_cluster' 
from the Gaussian Mixture Model (GMM). 
Why? If the cache grows to 100,000 queries, comparing a new query against every cached 
query is an O(N) bottleneck. By routing the query to its specific semantic cluster bucket 
first, we reduce the search space to O(N/K), vastly improving cache lookup efficiency.
"""

class SemanticCache:
    
    """
    THE TUNABLE DECISION: SIMILARITY THRESHOLD (0.88)
    The core of this cache relies on the Cosine Similarity threshold. 
    - If set too high (e.g., 0.95), the system demands near-exact lexical matches, defeating 
      the purpose of a semantic cache (high miss rate on paraphrases).
    - If set too low (e.g., 0.75), the system triggers false positives, returning answers 
      for vaguely related but distinct questions.
    At 0.88, the model perfectly tolerates varying sentence structures and synonyms while 
    maintaining a strict boundary against topic drift.
    """

    def __init__(self, similarity_threshold=0.88, max_bucket_size=50):
        self.store = {}
        self.threshold = similarity_threshold
        self.max_bucket_size = max_bucket_size
        self.hits = 0
        self.misses = 0

    def check(self, query_embedding, dominant_cluster):
        if dominant_cluster not in self.store:
            self.misses += 1
            return None

        bucket = self.store[dominant_cluster]
        best_match = None
        highest_score = -1

        for cached_embedding, cached_query, cached_result in bucket:
            # Vectors are pre-normalized, so dot product is exact cosine similarity
            score = np.dot(query_embedding, cached_embedding)
            if score > highest_score:
                highest_score = score
                best_match = (cached_query, cached_result, score)

        if highest_score >= self.threshold:
            self.hits += 1
            return best_match
            
        self.misses += 1
        return None

    def add(self, query_embedding, query_text, result_text, dominant_cluster):
        if dominant_cluster not in self.store:
            self.store[dominant_cluster] = []
            
        bucket = self.store[dominant_cluster]
        
        # Memory Safety: If the bucket gets too large, remove the oldest cached query
        if len(bucket) >= self.max_bucket_size:
            bucket.pop(0)
            
        bucket.append((query_embedding, query_text, result_text))
        
    def clear(self):
        self.store = {}
        self.hits = 0
        self.misses = 0
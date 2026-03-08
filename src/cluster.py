from sklearn.mixture import GaussianMixture
import numpy as np
import joblib
import os

class FuzzyClusterer:
    def __init__(self, n_components=15):
        self.gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42)
        
    def fit(self, embeddings):
        print("Training Gaussian Mixture Model...")
        self.gmm.fit(embeddings)
        
    def predict_cluster(self, query_embedding):
        cluster_probs = self.gmm.predict_proba(query_embedding)[0]
        dominant_cluster = int(np.argmax(cluster_probs))
        return dominant_cluster

    def save(self, filepath):
        print(f"Saving GMM model to {filepath}...")
        joblib.dump(self.gmm, filepath)

    def load(self, filepath):
        if os.path.exists(filepath):
            print(f"Loading GMM model from {filepath}...")
            self.gmm = joblib.load(filepath)
            return True
        return False
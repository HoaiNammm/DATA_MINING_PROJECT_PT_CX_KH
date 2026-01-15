import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
import hdbscan
import logging
from typing import Tuple, Dict, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class KMeansClustering:
    """K-Means clustering."""
    
    def __init__(self, n_clusters: int = 5, init: str = 'k-means++',
                 max_iter: int = 300, random_state: int = 42, n_init: int = 10):
        """
        Initialize K-Means.
        
        Args:
            n_clusters: Number of clusters
            init: Initialization method
            max_iter: Maximum iterations
            random_state: Random state
            n_init: Number of initializations
        """
        self.n_clusters = n_clusters
        self.model = KMeans(
            n_clusters=n_clusters,
            init=init,
            max_iter=max_iter,
            random_state=random_state,
            n_init=n_init
        )
        self.labels = None
        self.silhouette_score = None
    
    def fit(self, features: np.ndarray) -> 'KMeansClustering':
        """Fit K-Means model."""
        logger.info(f"Fitting K-Means with {self.n_clusters} clusters...")
        self.model.fit(features)
        self.labels = self.model.labels_
        
        # Calculate silhouette score
        self.silhouette_score = silhouette_score(features, self.labels)
        logger.info(f"Silhouette Score: {self.silhouette_score:.4f}")
        
        return self
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict cluster labels."""
        return self.model.predict(features)
    
    def get_cluster_centers(self) -> np.ndarray:
        """Get cluster centers."""
        return self.model.cluster_centers_
    
    def get_silhouette_samples(self, features: np.ndarray) -> np.ndarray:
        """Get silhouette coefficient for each sample."""
        return silhouette_samples(features, self.labels)


class HDBSCANClustering:
    """HDBSCAN clustering."""
    
    def __init__(self, min_cluster_size: int = 10, min_samples: int = 5,
                 metric: str = 'euclidean'):
        """
        Initialize HDBSCAN.
        
        Args:
            min_cluster_size: Minimum cluster size
            min_samples: Minimum samples
            metric: Distance metric
        """
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.metric = metric
        self.model = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=metric
        )
        self.labels = None
    
    def fit(self, features: np.ndarray) -> 'HDBSCANClustering':
        """Fit HDBSCAN model."""
        logger.info(f"Fitting HDBSCAN (min_cluster_size={self.min_cluster_size})...")
        self.model.fit(features)
        self.labels = self.model.labels_
        
        n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        n_noise = list(self.labels).count(-1)
        
        logger.info(f"Number of clusters: {n_clusters}")
        logger.info(f"Number of noise points: {n_noise}")
        
        return self
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict cluster labels."""
        return self.model.predict(features)


class ClusterAnalyzer:
    """Analyze and interpret clusters."""
    
    @staticmethod
    def get_top_terms_per_cluster(features: np.ndarray, labels: np.ndarray,
                                   feature_names: np.ndarray, n_terms: int = 10) -> Dict[int, List[str]]:
        """
        Get top terms for each cluster using TF-IDF features.
        
        Args:
            features: TF-IDF feature matrix
            labels: Cluster labels
            feature_names: Feature names
            n_terms: Number of top terms
            
        Returns:
            Dictionary mapping cluster id to list of top terms
        """
        top_terms = {}
        
        for cluster_id in set(labels):
            if cluster_id == -1:  # Skip noise points in HDBSCAN
                continue
            
            # Get mask for this cluster
            mask = labels == cluster_id
            cluster_features = features[mask]
            
            # Calculate mean feature values
            mean_features = cluster_features.mean(axis=0)
            
            # Get top indices
            top_indices = mean_features.argsort()[-n_terms:][::-1]
            
            # Get feature names
            top_feature_names = [feature_names[i] for i in top_indices]
            top_terms[cluster_id] = top_feature_names
        
        return top_terms
    
    @staticmethod
    def get_cluster_sizes(labels: np.ndarray) -> Dict[int, int]:
        """Get size of each cluster."""
        unique, counts = np.unique(labels, return_counts=True)
        return dict(zip(unique, counts))
    
    @staticmethod
    def get_representative_docs(texts: pd.Series, labels: np.ndarray,
                                features: np.ndarray, n_docs: int = 1) -> Dict[int, List[Tuple[int, float]]]:
        """
        Get most representative documents for each cluster.
        
        Args:
            texts: Original texts
            labels: Cluster labels
            features: Feature matrix (TF-IDF or embeddings)
            n_docs: Number of representative docs per cluster
            
        Returns:
            Dictionary mapping cluster id to list of (doc_index, distance_to_center) tuples
        """
        representative = {}
        
        for cluster_id in set(labels):
            if cluster_id == -1:  # Skip noise
                continue
            
            mask = labels == cluster_id
            cluster_indices = np.where(mask)[0]
            cluster_features = features[mask]
            
            # Calculate cluster center
            center = cluster_features.mean(axis=0)
            
            # Calculate distance to center
            distances = np.linalg.norm(cluster_features - center, axis=1)
            
            # Get closest docs (most representative)
            closest_indices = distances.argsort()[:n_docs]
            closest_docs = [
                (cluster_indices[i], distances[i]) 
                for i in closest_indices
            ]
            representative[cluster_id] = closest_docs
        
        return representative


class ClusteringPipeline:
    """Complete clustering pipeline."""
    
    def __init__(self, method: str = 'kmeans', **kwargs):
        """
        Initialize clustering pipeline.
        
        Args:
            method: Clustering method ('kmeans' or 'hdbscan')
            **kwargs: Arguments for the clustering method
        """
        self.method = method
        
        if method == 'kmeans':
            self.clusterer = KMeansClustering(**kwargs)
        elif method == 'hdbscan':
            self.clusterer = HDBSCANClustering(**kwargs)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.features = None
        self.texts = None
        self.feature_names = None
    
    def fit(self, features: np.ndarray, texts: pd.Series = None,
            feature_names: np.ndarray = None) -> 'ClusteringPipeline':
        """
        Fit clustering model.
        
        Args:
            features: Feature matrix
            texts: Original texts (optional)
            feature_names: Feature names (optional)
        """
        self.features = features
        self.texts = texts
        self.feature_names = feature_names
        
        self.clusterer.fit(features)
        return self
    
    def get_clusters(self) -> np.ndarray:
        """Get cluster labels."""
        return self.clusterer.labels
    
    def get_cluster_info(self, n_terms: int = 10, n_docs: int = 1) -> Dict:
        """
        Get comprehensive cluster information.
        
        Args:
            n_terms: Number of top terms per cluster
            n_docs: Number of representative docs per cluster
            
        Returns:
            Dictionary with cluster information
        """
        info = {
            'cluster_sizes': ClusterAnalyzer.get_cluster_sizes(self.clusterer.labels)
        }
        
        if self.feature_names is not None:
            info['top_terms'] = ClusterAnalyzer.get_top_terms_per_cluster(
                self.features, self.clusterer.labels, self.feature_names, n_terms
            )
        
        if self.texts is not None:
            info['representative_docs'] = ClusterAnalyzer.get_representative_docs(
                self.texts, self.clusterer.labels, self.features, n_docs
            )
        
        return info


if __name__ == "__main__":
    # Test
    X = np.random.rand(100, 10)
    
    # K-Means
    kmeans = KMeansClustering(n_clusters=3)
    kmeans.fit(X)
    print(f"K-Means Silhouette Score: {kmeans.silhouette_score:.4f}")
    
    # HDBSCAN
    hdbscan_clusterer = HDBSCANClustering(min_cluster_size=10)
    hdbscan_clusterer.fit(X)
    print(f"HDBSCAN Labels: {np.unique(hdbscan_clusterer.labels)}")

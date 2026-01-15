import pandas as pd
import numpy as np
from sklearn.metrics import (
    confusion_matrix, classification_report, mean_absolute_error,
    mean_squared_error, r2_score, f1_score, accuracy_score
)
import logging
from typing import Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RegressionMetrics:
    """Regression evaluation metrics."""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Calculate regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary with metrics
        """
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        
        metrics = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mape': mape
        }
        
        return metrics


class ClassificationMetrics:
    """Classification evaluation metrics."""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                         y_proba: Optional[np.ndarray] = None) -> Dict:
        """
        Calculate classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Probability predictions (optional)
            
        Returns:
            Dictionary with metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
            'classification_report': classification_report(y_true, y_pred, output_dict=True)
        }
        
        return metrics


class ClusteringMetrics:
    """Clustering evaluation metrics."""
    
    @staticmethod
    def silhouette_analysis(silhouette_values: np.ndarray, labels: np.ndarray) -> Dict:
        """
        Analyze silhouette scores.
        
        Args:
            silhouette_values: Silhouette coefficient for each sample
            labels: Cluster labels
            
        Returns:
            Dictionary with silhouette analysis
        """
        analysis = {
            'overall_score': np.mean(silhouette_values),
            'min_score': np.min(silhouette_values),
            'max_score': np.max(silhouette_values)
        }
        
        # Per-cluster analysis
        for cluster_id in set(labels):
            mask = labels == cluster_id
            cluster_values = silhouette_values[mask]
            analysis[f'cluster_{cluster_id}_mean'] = np.mean(cluster_values)
            analysis[f'cluster_{cluster_id}_std'] = np.std(cluster_values)
        
        return analysis


class TopicMetrics:
    """Topic modeling evaluation metrics."""
    
    @staticmethod
    def calculate_topic_coherence(topics: Dict[int, list]) -> Dict:
        """
        Calculate topic coherence (simple metric based on top words).
        
        Args:
            topics: Dictionary of topics with top words
            
        Returns:
            Dictionary with coherence analysis
        """
        coherence = {
            'n_topics': len(topics),
            'avg_top_words': np.mean([len(words) for words in topics.values()])
        }
        
        return coherence


class EvaluationReport:
    """Generate comprehensive evaluation reports."""
    
    def __init__(self):
        """Initialize evaluation report generator."""
        self.results = {}
    
    def add_classification_results(self, model_name: str, y_true: np.ndarray,
                                   y_pred: np.ndarray, y_proba: Optional[np.ndarray] = None):
        """Add classification results."""
        self.results[model_name] = {
            'type': 'classification',
            'metrics': ClassificationMetrics.calculate_metrics(y_true, y_pred, y_proba)
        }
    
    def add_regression_results(self, model_name: str, y_true: np.ndarray,
                               y_pred: np.ndarray):
        """Add regression results."""
        self.results[model_name] = {
            'type': 'regression',
            'metrics': RegressionMetrics.calculate_metrics(y_true, y_pred)
        }
    
    def add_clustering_results(self, model_name: str, silhouette_values: np.ndarray,
                               labels: np.ndarray):
        """Add clustering results."""
        self.results[model_name] = {
            'type': 'clustering',
            'metrics': ClusteringMetrics.silhouette_analysis(silhouette_values, labels)
        }
    
    def get_summary(self) -> str:
        """Get text summary of all results."""
        summary = "=" * 80 + "\n"
        summary += "EVALUATION REPORT\n"
        summary += "=" * 80 + "\n\n"
        
        for model_name, result in self.results.items():
            summary += f"Model: {model_name}\n"
            summary += f"Type: {result['type']}\n"
            summary += "-" * 40 + "\n"
            
            for metric, value in result['metrics'].items():
                if isinstance(value, (list, dict)):
                    summary += f"{metric}:\n"
                    summary += f"  {value}\n"
                else:
                    summary += f"{metric}: {value:.4f}\n"
            
            summary += "\n"
        
        return summary
    
    def get_dataframe_summary(self, result_type: str = 'classification') -> pd.DataFrame:
        """Get results as DataFrame."""
        data = []
        
        for model_name, result in self.results.items():
            if result['type'] == result_type:
                row = {'Model': model_name}
                row.update(result['metrics'])
                data.append(row)
        
        return pd.DataFrame(data)


if __name__ == "__main__":
    report = EvaluationReport()
    
    # Test classification
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    report.add_classification_results('TestModel', y_true, y_pred)
    
    print(report.get_summary())

import pandas as pd
import numpy as np
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import learning_curve
from sklearn.metrics import accuracy_score, f1_score
import logging
from typing import Tuple, Dict, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SemiSupervisedLearning:
    """Semi-supervised learning with label spreading and self-training."""
    
    def __init__(self, method: str = 'label_spreading', **kwargs):
        """
        Initialize semi-supervised learner.
        
        Args:
            method: 'label_spreading' or 'self_training'
            **kwargs: Arguments for the method
        """
        self.method = method
        
        if method == 'label_spreading':
            alpha = kwargs.get('alpha', 0.2)
            max_iter = kwargs.get('max_iter', 100)
            self.model = LabelSpreading(alpha=alpha, max_iter=max_iter)
        elif method == 'self_training':
            base_estimator = LogisticRegression(max_iter=1000)
            threshold = kwargs.get('threshold', 0.8)
            max_iter = kwargs.get('max_iter', 20)
            # sklearn 1.2+ renamed base_estimator → estimator
            try:
                self.model = SelfTrainingClassifier(
                    estimator=base_estimator,
                    threshold=threshold,
                    max_iter=max_iter
                )
            except TypeError:
                self.model = SelfTrainingClassifier(
                    base_estimator=base_estimator,
                    threshold=threshold,
                    max_iter=max_iter
                )
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.y_train_full = None
        self.pseudo_labels = None
        self.confidence_scores = None
    
    def fit(self, X: np.ndarray, y_partial: np.ndarray) -> 'SemiSupervisedLearning':
        """
        Fit semi-supervised model.
        
        Args:
            X: Feature matrix
            y_partial: Partial labels (-1 for unlabeled)
        """
        logger.info(f"Training {self.method} with {(y_partial != -1).sum()} labeled samples...")
        self.model.fit(X, y_partial)
        
        # Get pseudo-labels
        self.pseudo_labels = self.model.transduction_
        self.y_train_full = self.pseudo_labels
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def get_pseudo_labels(self) -> np.ndarray:
        """Get pseudo-labels for unlabeled data."""
        return self.pseudo_labels


class PseudoLabelAnalyzer:
    """Analyze pseudo-labels from semi-supervised learning."""
    
    @staticmethod
    def analyze_errors(y_true: np.ndarray, y_pseudo: np.ndarray,
                       texts: pd.Series, original_labels: np.ndarray) -> Dict:
        """
        Analyze errors in pseudo-labeling.
        
        Args:
            y_true: True labels
            y_pseudo: Pseudo-labels
            texts: Original texts
            original_labels: Original labels (-1 for unlabeled)
            
        Returns:
            Dictionary with error analysis
        """
        errors = {}
        
        # Errors only in originally unlabeled data
        unlabeled_mask = original_labels == -1
        errors_in_unlabeled = y_true[unlabeled_mask] != y_pseudo[unlabeled_mask]
        
        errors['total_pseudo_errors'] = errors_in_unlabeled.sum()
        errors['error_rate'] = errors_in_unlabeled.sum() / unlabeled_mask.sum()
        
        if errors_in_unlabeled.sum() > 0:
            error_texts = texts[unlabeled_mask][errors_in_unlabeled].values
            
            # Analyze by text length and rarity
            error_lengths = [len(text.split()) for text in error_texts]
            errors['error_by_length'] = {
                'mean': np.mean(error_lengths),
                'short': (np.array(error_lengths) < 5).sum(),
                'long': (np.array(error_lengths) > 100).sum()
            }
            
            # Analyze by rarity (word frequency)
            from collections import Counter
            all_words = Counter()
            for text in texts:
                all_words.update(text.split())
            
            error_word_freqs = []
            for text in error_texts:
                word_freqs = [all_words[word] for word in text.split()]
                if word_freqs:
                    error_word_freqs.append(np.mean(word_freqs))
            
            errors['error_by_rarity'] = {
                'mean_word_freq': np.mean(error_word_freqs) if error_word_freqs else 0,
                'rare_words': sum(1 for f in error_word_freqs if f < 5)
            }
        
        return errors


class LearningCurveAnalyzer:
    """Analyze learning curves with varying amounts of labeled data."""
    
    @staticmethod
    def learning_curve_analysis(X: np.ndarray, y: np.ndarray,
                                label_fractions: List[float],
                                base_estimator=None,
                                random_state: int = 42,
                                max_samples: int = 50000) -> Dict:
        """
        Analyze learning curve with varying label percentages.
        
        Args:
            X: Feature matrix
            y: Labels
            label_fractions: List of label fractions to test
            base_estimator: Base classifier
            random_state: Random state
            max_samples: Max samples to use (prevents OOM on large datasets)
            
        Returns:
            Dictionary with learning curve results
        """
        if base_estimator is None:
            base_estimator = LogisticRegression(max_iter=1000, random_state=random_state)
        
        # Subsample to avoid OOM / excessive compute on large datasets
        if len(y) > max_samples:
            logger.info(f"Subsampling from {len(y)} to {max_samples} for learning curve analysis...")
            rng = np.random.RandomState(random_state)
            idx = rng.choice(len(y), max_samples, replace=False)
            X, y = X[idx], y[idx]

        results = {
            'label_fractions': label_fractions,
            'train_scores': [],
            'test_scores': [],
            'f1_scores': []
        }
        
        # Use 80-20 train-test split
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_state
        )
        
        for fraction in label_fractions:
            logger.info(f"Training with {fraction*100:.1f}% labeled data...")
            
            # Create partial labels
            n_labeled = int(len(y_train) * fraction)
            indices = np.random.RandomState(random_state).permutation(len(y_train))[:n_labeled]
            
            y_partial = np.full_like(y_train, -1)
            y_partial[indices] = y_train[indices]
            
            # Train model
            model = SemiSupervisedLearning(
                method='self_training',
                threshold=0.8,
                max_iter=10
            )
            model.fit(X_train, y_partial)
            
            # Evaluate
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            train_acc = accuracy_score(y_train, y_pred_train)
            test_acc = accuracy_score(y_test, y_pred_test)
            test_f1 = f1_score(y_test, y_pred_test, average='macro', zero_division=0)
            
            results['train_scores'].append(train_acc)
            results['test_scores'].append(test_acc)
            results['f1_scores'].append(test_f1)
            
            logger.info(f"  Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}, F1: {test_f1:.4f}")
        
        return results


class SemiSupervisedPipeline:
    """Complete semi-supervised learning pipeline."""
    
    def __init__(self, method: str = 'label_spreading', label_fraction: float = 0.1,
                 random_state: int = 42, max_samples: int = 10000):
        """
        Initialize pipeline.
        
        Args:
            method: Semi-supervised method
            label_fraction: Fraction of data to label
            random_state: Random state
            max_samples: Max samples to use (LabelSpreading is O(n²), cap to prevent OOM)
        """
        self.method = method
        self.label_fraction = label_fraction
        self.random_state = random_state
        self.max_samples = max_samples
        self.ssl_model = None
        self.X_train = None
        self.y_partial = None
        self.original_labels = None
        self.subsample_idx = None  # indices used if subsampling was applied
    
    def create_partial_labels(self, y_full: np.ndarray) -> np.ndarray:
        """
        Create partial labels by randomly selecting labeled samples.
        
        Args:
            y_full: Full labels
            
        Returns:
            Partial labels array with -1 for unlabeled
        """
        y_partial = np.full_like(y_full, -1)
        n_labeled = int(len(y_full) * self.label_fraction)
        
        indices = np.random.RandomState(self.random_state).permutation(len(y_full))[:n_labeled]
        y_partial[indices] = y_full[indices]
        
        logger.info(f"Created partial labels: {(y_partial != -1).sum()} labeled, {(y_partial == -1).sum()} unlabeled")
        
        return y_partial
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'SemiSupervisedPipeline':
        """
        Fit semi-supervised model.
        
        Args:
            X: Feature matrix
            y: Full labels
        """
        # Subsample to avoid OOM (LabelSpreading builds n×n kernel matrix)
        if len(y) > self.max_samples:
            logger.info(f"Subsampling from {len(y)} to {self.max_samples} for semi-supervised fitting...")
            rng = np.random.RandomState(self.random_state)
            self.subsample_idx = rng.choice(len(y), self.max_samples, replace=False)
            X = X[self.subsample_idx]
            y = y[self.subsample_idx]
        else:
            self.subsample_idx = np.arange(len(y))

        self.X_train = X
        self.original_labels = y.copy()
        
        # Create partial labels
        self.y_partial = self.create_partial_labels(y)
        
        # Fit model
        self.ssl_model = SemiSupervisedLearning(
            method=self.method,
            alpha=0.2,
            max_iter=100,
            threshold=0.8
        )
        self.ssl_model.fit(X, self.y_partial)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.ssl_model.predict(X)
    
    def get_pseudo_labels(self) -> np.ndarray:
        """Get pseudo-labels."""
        return self.ssl_model.pseudo_labels


if __name__ == "__main__":
    # Test
    X = np.random.rand(200, 50)
    y = np.random.randint(0, 2, 200)
    
    # Create partial labels
    pipeline = SemiSupervisedPipeline(label_fraction=0.1)
    pipeline.fit(X, y)
    
    y_pred = pipeline.predict(X)
    print(f"Predictions shape: {y_pred.shape}")
    
    # Learning curve
    analyzer = LearningCurveAnalyzer()
    results = analyzer.learning_curve_analysis(
        X, y,
        label_fractions=[0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    )
    print(f"Learning curve results: {results}")

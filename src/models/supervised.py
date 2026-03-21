import pandas as pd
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import logging
from typing import Tuple, Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NaiveBayesClassifier:
    """Multinomial Naive Bayes classifier."""
    
    def __init__(self, alpha: float = 1.0):
        """Initialize Naive Bayes."""
        self.alpha = alpha
        self.model = MultinomialNB(alpha=alpha)
        self.classes = None
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'NaiveBayesClassifier':
        """Fit the model."""
        logger.info("Training Naive Bayes...")
        self.model.fit(X_train, y_train)
        self.classes = self.model.classes_
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions."""
        return self.model.predict_proba(X)


class LogisticRegressionClassifier:
    """Logistic Regression classifier."""
    
    def __init__(self, C: float = 1.0, max_iter: int = 1000, solver: str = 'lbfgs'):
        """Initialize Logistic Regression."""
        self.C = C
        self.max_iter = max_iter
        self.solver = solver
        self.model = LogisticRegression(C=C, max_iter=max_iter, solver=solver)
        self.classes = None
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'LogisticRegressionClassifier':
        """Fit the model."""
        logger.info("Training Logistic Regression...")
        self.model.fit(X_train, y_train)
        self.classes = self.model.classes_
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions."""
        return self.model.predict_proba(X)


class SVMClassifier:
    """Support Vector Machine classifier (uses LinearSVC for scalability)."""
    
    def __init__(self, C: float = 1.0, kernel: str = 'linear', gamma: str = 'scale'):
        """Initialize SVM with LinearSVC (scales to millions of samples)."""
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        # Use LinearSVC wrapped in CalibratedClassifierCV for probability support
        # LinearSVC is O(n) vs SVC's O(n²) — essential for large datasets
        base = LinearSVC(C=C, max_iter=2000)
        self.model = CalibratedClassifierCV(base, cv=2)  # cv=2 is faster than cv=3
        self.classes = None
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'SVMClassifier':
        """Fit the model."""
        logger.info(f"Training SVM (kernel={self.kernel})...")
        self.model.fit(X_train, y_train)
        self.classes = self.model.classes_
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions."""
        return self.model.predict_proba(X)


class SentimentClassifier:
    """Complete sentiment classification pipeline."""
    
    def __init__(self, model_type: str = 'logistic_regression', **kwargs):
        """
        Initialize classifier.
        
        Args:
            model_type: Type of model ('naive_bayes', 'logistic_regression', 'svm', 'lstm')
            **kwargs: Arguments for the model
        """
        self.model_type = model_type
        
        if model_type == 'naive_bayes':
            self.model = NaiveBayesClassifier(**kwargs)
        elif model_type == 'logistic_regression':
            self.model = LogisticRegressionClassifier(**kwargs)
        elif model_type == 'svm':
            self.model = SVMClassifier(**kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.scaler = None
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'SentimentClassifier':
        """Fit the model."""
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions."""
        return self.model.predict_proba(X)


class ClassificationEvaluator:
    """Evaluate classification models."""
    
    @staticmethod
    def evaluate(y_true: np.ndarray, y_pred: np.ndarray,
                 y_proba: Optional[np.ndarray] = None) -> Dict:
        """
        Evaluate classification model.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Probability predictions (optional)
            
        Returns:
            Dictionary with evaluation metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'classification_report': classification_report(y_true, y_pred, output_dict=True)
        }
        
        if y_proba is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1], average='macro')
            except:
                metrics['roc_auc'] = None
        
        return metrics
    
    @staticmethod
    def analyze_errors(y_true: np.ndarray, y_pred: np.ndarray, texts: pd.Series,
                       error_types: Optional[Dict] = None) -> Dict:
        """
        Analyze classification errors.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            texts: Original texts
            error_types: Optional dictionary to categorize error types
            
        Returns:
            Dictionary with error analysis
        """
        errors = {
            'total_errors': (y_true != y_pred).sum(),
            'error_rate': (y_true != y_pred).sum() / len(y_true),
            'error_indices': np.where(y_true != y_pred)[0],
            'error_texts': texts[y_true != y_pred].values,
            'error_true_labels': y_true[y_true != y_pred],
            'error_pred_labels': y_pred[y_true != y_pred]
        }
        
        # Analyze by text length
        error_lengths = [len(text.split()) for text in errors['error_texts']]
        errors['error_by_length'] = {
            'mean_length': np.mean(error_lengths) if error_lengths else 0,
            'min_length': np.min(error_lengths) if error_lengths else 0,
            'max_length': np.max(error_lengths) if error_lengths else 0
        }
        
        return errors


if __name__ == "__main__":
    # Test
    X_train = np.random.rand(100, 50)
    X_test = np.random.rand(20, 50)
    y_train = np.random.randint(0, 2, 100)
    y_test = np.random.randint(0, 2, 20)
    
    # Test Logistic Regression
    clf = SentimentClassifier('logistic_regression')
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    
    metrics = ClassificationEvaluator.evaluate(y_test, y_pred, y_proba)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1-Macro: {metrics['f1_macro']:.4f}")

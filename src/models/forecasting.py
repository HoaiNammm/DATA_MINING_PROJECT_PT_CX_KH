import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import logging
from typing import Tuple, Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaselineRegressor:
    """Baseline regressors (Ridge, Linear)."""
    
    def __init__(self, method: str = 'ridge', **kwargs):
        """
        Initialize baseline regressor.
        
        Args:
            method: 'ridge' or 'linear'
            **kwargs: Arguments for the regressor
        """
        self.method = method
        
        if method == 'ridge':
            alpha = kwargs.get('alpha', 1.0)
            self.model = Ridge(alpha=alpha)
        elif method == 'linear':
            self.model = LinearRegression()
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'BaselineRegressor':
        """Fit the model."""
        logger.info(f"Training {self.method} regressor...")
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)


class AdvancedRegressor:
    """Advanced regressors (SVR, XGBoost)."""
    
    def __init__(self, method: str = 'svr', **kwargs):
        """
        Initialize advanced regressor.
        
        Args:
            method: 'svr' or 'xgb'
            **kwargs: Arguments for the regressor
        """
        self.method = method
        
        if method == 'svr':
            kernel = kwargs.get('kernel', 'rbf')
            C = kwargs.get('C', 100)
            epsilon = kwargs.get('epsilon', 0.1)
            gamma = kwargs.get('gamma', 'scale')
            self.model = SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma)
        elif method == 'xgb':
            n_estimators = kwargs.get('n_estimators', 100)
            learning_rate = kwargs.get('learning_rate', 0.1)
            max_depth = kwargs.get('max_depth', 5)
            random_state = kwargs.get('random_state', 42)
            self.model = xgb.XGBRegressor(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=random_state,
                verbosity=0
            )
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'AdvancedRegressor':
        """Fit the model."""
        logger.info(f"Training {self.method} regressor...")
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance (for XGBoost)."""
        if self.method == 'xgb' and hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        return None


class RatingRegressor:
    """Rating prediction from review content."""
    
    def __init__(self, method: str = 'ridge', **kwargs):
        """
        Initialize rating regressor.
        
        Args:
            method: Baseline or advanced method
            **kwargs: Method-specific arguments
        """
        self.method = method
        self.is_advanced = method in ['svr', 'xgb']
        
        if self.is_advanced:
            self.model = AdvancedRegressor(method=method, **kwargs)
        else:
            self.model = BaselineRegressor(method=method, **kwargs)
        
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'RatingRegressor':
        """Fit the model."""
        self.X_train = X_train
        self.y_train = y_train
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate the model.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        y_pred = self.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        metrics = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'y_pred': y_pred,
            'y_test': y_test
        }
        
        return metrics


class RegressionPipeline:
    """Complete regression pipeline for rating prediction."""
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        """
        Initialize regression pipeline.
        
        Args:
            test_size: Test set fraction
            random_state: Random state
        """
        self.test_size = test_size
        self.random_state = random_state
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.baseline_models = {}
        self.advanced_models = {}
        self.results = {}
    
    def prepare_data(self, X: np.ndarray, y: np.ndarray) -> 'RegressionPipeline':
        """
        Prepare training and test data.
        
        Args:
            X: Feature matrix
            y: Target values (ratings)
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state
        )
        
        logger.info(f"Train size: {len(self.X_train)}, Test size: {len(self.X_test)}")
        return self
    
    def train_baseline_models(self) -> 'RegressionPipeline':
        """Train baseline models."""
        logger.info("Training baseline models...")
        
        baseline_methods = ['ridge', 'linear']
        for method in baseline_methods:
            logger.info(f"  Training {method}...")
            model = RatingRegressor(method=method)
            model.fit(self.X_train, self.y_train)
            metrics = model.evaluate(self.X_test, self.y_test)
            
            self.baseline_models[method] = model
            self.results[method] = metrics
            
            logger.info(f"    MAE: {metrics['mae']:.4f}, RMSE: {metrics['rmse']:.4f}, R²: {metrics['r2']:.4f}")
        
        return self
    
    def train_advanced_models(self) -> 'RegressionPipeline':
        """Train advanced models."""
        logger.info("Training advanced models...")
        
        advanced_methods = {
            'svr': {'kernel': 'rbf', 'C': 100, 'epsilon': 0.1},
            'xgb': {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 5}
        }
        
        for method, kwargs in advanced_methods.items():
            logger.info(f"  Training {method}...")
            model = RatingRegressor(method=method, **kwargs)
            model.fit(self.X_train, self.y_train)
            metrics = model.evaluate(self.X_test, self.y_test)
            
            self.advanced_models[method] = model
            self.results[method] = metrics
            
            logger.info(f"    MAE: {metrics['mae']:.4f}, RMSE: {metrics['rmse']:.4f}, R²: {metrics['r2']:.4f}")
        
        return self
    
    def get_best_model(self, metric: str = 'rmse') -> Tuple[str, RatingRegressor]:
        """
        Get best model based on metric.
        
        Args:
            metric: Metric to compare ('mae', 'rmse', 'r2')
            
        Returns:
            Tuple of (model_name, model)
        """
        best_model = None
        best_score = float('inf') if metric != 'r2' else float('-inf')
        best_name = None
        
        for model_name, metrics in self.results.items():
            score = metrics[metric]
            
            if metric == 'r2':
                is_better = score > best_score
            else:
                is_better = score < best_score
            
            if is_better:
                best_score = score
                best_name = model_name
        
        if best_name in self.baseline_models:
            best_model = self.baseline_models[best_name]
        else:
            best_model = self.advanced_models[best_name]
        
        return best_name, best_model
    
    def get_results_summary(self) -> pd.DataFrame:
        """Get summary of all model results."""
        summary = []
        
        for model_name, metrics in self.results.items():
            summary.append({
                'Model': model_name,
                'MAE': metrics['mae'],
                'RMSE': metrics['rmse'],
                'R²': metrics['r2']
            })
        
        return pd.DataFrame(summary)


if __name__ == "__main__":
    # Test
    X = np.random.rand(200, 50)
    y = np.random.rand(200) * 5  # Ratings 0-5
    
    pipeline = RegressionPipeline()
    pipeline.prepare_data(X, y)
    pipeline.train_baseline_models()
    pipeline.train_advanced_models()
    
    print(pipeline.get_results_summary())

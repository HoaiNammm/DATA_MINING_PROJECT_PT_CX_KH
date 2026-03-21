import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Load and manage data from raw sources."""
    
    def __init__(self, train_path: str, test_path: str):
        """Initialize data loader with file paths."""
        self.train_path = Path(train_path)
        self.test_path = Path(test_path)
        self.train_data = None
        self.test_data = None
    
    def _load_csv(self, path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
        """Load a CSV, auto-assigning headers if the file has none."""
        # Peek at the first row to detect whether a header exists
        raw = pd.read_csv(path, nrows=5, header=None, on_bad_lines='skip')
        # If the first cell is numeric the file has no header row
        try:
            float(raw.iloc[0, 0])
            has_header = False
        except (ValueError, TypeError):
            has_header = True

        if has_header:
            df = pd.read_csv(path, nrows=nrows, on_bad_lines='skip')
        else:
            # Assign standard column names based on column count
            ncols = raw.shape[1]
            if ncols == 3:
                col_names = ['rating', 'title', 'text']
            elif ncols == 2:
                col_names = ['rating', 'text']
            else:
                col_names = [f'col_{i}' for i in range(ncols)]
            df = pd.read_csv(path, nrows=nrows, header=None,
                             names=col_names, on_bad_lines='skip')
        return df

    def load_data(self, nrows: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load training and test data.
        
        Args:
            nrows: Maximum number of rows to load (for testing)
            
        Returns:
            Tuple of (train_df, test_df)
        """
        logger.info(f"Loading training data from {self.train_path}")
        self.train_data = self._load_csv(self.train_path, nrows=nrows)

        logger.info(f"Loading test data from {self.test_path}")
        self.test_data = self._load_csv(self.test_path, nrows=nrows)
        
        logger.info(f"Train shape: {self.train_data.shape}")
        logger.info(f"Test shape: {self.test_data.shape}")
        
        return self.train_data, self.test_data
    
    def get_train_data(self) -> pd.DataFrame:
        """Get training data."""
        if self.train_data is None:
            self.load_data()
        return self.train_data
    
    def get_test_data(self) -> pd.DataFrame:
        """Get test data."""
        if self.test_data is None:
            self.load_data()
        return self.test_data
    
    def explore_data(self) -> dict:
        """Explore data structure and basic statistics."""
        if self.train_data is None:
            self.load_data()
        
        info = {
            'shape': self.train_data.shape,
            'columns': self.train_data.columns.tolist(),
            'dtypes': self.train_data.dtypes.to_dict(),
            'null_counts': self.train_data.isnull().sum().to_dict(),
            'head': self.train_data.head()
        }
        return info


if __name__ == "__main__":
    loader = DataLoader("data/raw/train.csv", "data/raw/test.csv")
    train, test = loader.load_data()
    print(train.head())

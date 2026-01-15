import pandas as pd
import numpy as np
import re
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import nltk
from typing import List, Tuple
import logging

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextCleaner:
    """Clean and preprocess text data."""
    
    def __init__(self, remove_stopwords: bool = True, lemmatize: bool = True):
        """
        Initialize text cleaner.
        
        Args:
            remove_stopwords: Whether to remove English stopwords
            lemmatize: Whether to lemmatize words
        """
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stop_words = set(stopwords.words('english')) if remove_stopwords else set()
        self.lemmatizer = WordNetLemmatizer() if lemmatize else None
    
    def clean_text(self, text: str) -> str:
        """
        Clean a single text string.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and digits but keep spaces
        text = re.sub(r'[^a-z\s]', '', text)
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove short tokens and stopwords
        tokens = [
            token for token in tokens 
            if len(token) >= 2 and (not self.remove_stopwords or token not in self.stop_words)
        ]
        
        # Lemmatize
        if self.lemmatize and self.lemmatizer:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        return ' '.join(tokens)
    
    def clean_texts(self, texts: pd.Series) -> pd.Series:
        """
        Clean multiple texts.
        
        Args:
            texts: Series of text strings
            
        Returns:
            Series of cleaned texts
        """
        logger.info(f"Cleaning {len(texts)} texts...")
        return texts.apply(self.clean_text)


class DataCleaner:
    """Clean and prepare data for analysis."""
    
    def __init__(self):
        """Initialize data cleaner."""
        self.text_cleaner = TextCleaner(remove_stopwords=True, lemmatize=True)
    
    def clean_data(self, df: pd.DataFrame, text_column: str = None, 
                   rating_column: str = None) -> pd.DataFrame:
        """
        Clean and prepare data.
        
        Args:
            df: Input dataframe
            text_column: Name of column containing text/reviews
            rating_column: Name of column containing ratings
            
        Returns:
            Cleaned dataframe
        """
        df = df.copy()
        
        # Handle missing values
        if text_column and text_column in df.columns:
            logger.info(f"Removing {df[text_column].isnull().sum()} null values in {text_column}")
            df = df[df[text_column].notnull()]
            
            # Clean text
            logger.info(f"Cleaning text in {text_column}")
            df[text_column] = self.text_cleaner.clean_texts(df[text_column])
            
            # Remove empty texts
            df = df[df[text_column].str.len() > 0]
        
        # Handle ratings
        if rating_column and rating_column in df.columns:
            df[rating_column] = pd.to_numeric(df[rating_column], errors='coerce')
            df = df[df[rating_column].notnull()]
        
        logger.info(f"Cleaned data shape: {df.shape}")
        return df
    
    def get_sentiment_label(self, rating: float, threshold: float = 3.0) -> str:
        """
        Convert rating to sentiment label.
        
        Args:
            rating: Rating value
            threshold: Threshold for positive sentiment (default: 3.0)
            
        Returns:
            'positive' or 'negative'
        """
        return 'positive' if rating >= threshold else 'negative'
    
    def add_sentiment_column(self, df: pd.DataFrame, rating_column: str, 
                            threshold: float = 3.0) -> pd.DataFrame:
        """
        Add sentiment column based on ratings.
        
        Args:
            df: Input dataframe
            rating_column: Name of column containing ratings
            threshold: Threshold for positive sentiment
            
        Returns:
            Dataframe with added sentiment column
        """
        df = df.copy()
        df['sentiment'] = df[rating_column].apply(
            lambda x: self.get_sentiment_label(x, threshold)
        )
        return df


if __name__ == "__main__":
    cleaner = DataCleaner()
    
    # Test with sample data
    sample_df = pd.DataFrame({
        'rating': [5, 4, 2, 1],
        'review': [
            'This is a GREAT product!!! https://example.com',
            'Really good quality, highly recommend',
            'Not bad but could be better',
            'Terrible experience, waste of money'
        ]
    })
    
    cleaned = cleaner.clean_data(sample_df, text_column='review', rating_column='rating')
    cleaned = cleaner.add_sentiment_column(cleaned, 'rating')
    print(cleaned)

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from gensim.models import Word2Vec, FastText
import logging
from typing import Tuple, List, Dict, Optional
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TfidfFeatureBuilder:
    """Build TF-IDF features from text."""
    
    def __init__(self, max_features: int = 1000, ngram_range: Tuple = (1, 2),
                 min_df: int = 2, max_df: float = 0.8):
        """
        Initialize TF-IDF vectorizer.
        
        Args:
            max_features: Maximum number of features
            ngram_range: N-gram range
            min_df: Minimum document frequency
            max_df: Maximum document frequency
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            lowercase=False,  # Already lowercased by cleaner
            stop_words=None  # Already removed by cleaner
        )
        self.feature_names = None
    
    def fit(self, texts: pd.Series):
        """Fit TF-IDF vectorizer on texts."""
        logger.info("Fitting TF-IDF vectorizer...")
        self.vectorizer.fit(texts)
        self.feature_names = self.vectorizer.get_feature_names_out()
        logger.info(f"Vocabulary size: {len(self.feature_names)}")
        return self
    
    def transform(self, texts: pd.Series) -> np.ndarray:
        """Transform texts to TF-IDF features."""
        return self.vectorizer.transform(texts).toarray()
    
    def fit_transform(self, texts: pd.Series) -> np.ndarray:
        """Fit and transform texts to TF-IDF features."""
        result = self.vectorizer.fit_transform(texts)
        self.feature_names = self.vectorizer.get_feature_names_out()
        return result.toarray()
    
    def get_feature_names(self) -> np.ndarray:
        """Get feature names."""
        return self.feature_names


class Word2VecEmbedding:
    """Build Word2Vec embeddings."""
    
    def __init__(self, embedding_dim: int = 100, window: int = 5, 
                 workers: int = 4, min_count: int = 2):
        """
        Initialize Word2Vec.
        
        Args:
            embedding_dim: Embedding dimension
            window: Context window size
            workers: Number of workers
            min_count: Minimum word frequency
        """
        self.embedding_dim = embedding_dim
        self.window = window
        self.workers = workers
        self.min_count = min_count
        self.model = None
    
    def fit(self, sentences: List[List[str]]):
        """Train Word2Vec on sentences."""
        logger.info("Training Word2Vec model...")
        self.model = Word2Vec(
            sentences=sentences,
            vector_size=self.embedding_dim,
            window=self.window,
            workers=self.workers,
            min_count=self.min_count,
            sg=1  # Skip-gram model
        )
        logger.info(f"Word2Vec vocabulary size: {len(self.model.wv)}")
        return self
    
    def get_document_embeddings(self, sentences: List[List[str]]) -> np.ndarray:
        """Get document-level embeddings (average of word embeddings)."""
        embeddings = []
        for sentence in sentences:
            valid_vectors = [
                self.model.wv[word] for word in sentence 
                if word in self.model.wv
            ]
            if valid_vectors:
                embeddings.append(np.mean(valid_vectors, axis=0))
            else:
                embeddings.append(np.zeros(self.embedding_dim))
        return np.array(embeddings)


class TopicModeling:
    """Topic modeling using LDA."""
    
    def __init__(self, n_topics: int = 5, max_iter: int = 10, 
                 random_state: int = 42):
        """
        Initialize LDA.
        
        Args:
            n_topics: Number of topics
            max_iter: Maximum iterations
            random_state: Random state
        """
        self.n_topics = n_topics
        self.max_iter = max_iter
        self.random_state = random_state
        self.count_vectorizer = None
        self.lda_model = None
        self.feature_names = None
    
    def fit(self, texts: pd.Series):
        """Fit LDA model."""
        logger.info("Fitting LDA model...")
        self.count_vectorizer = CountVectorizer(
            max_features=1000,
            min_df=2,
            max_df=0.8,
            lowercase=False,
            stop_words=None
        )
        
        doc_term_matrix = self.count_vectorizer.fit_transform(texts)
        self.feature_names = self.count_vectorizer.get_feature_names_out()
        
        self.lda_model = LatentDirichletAllocation(
            n_components=self.n_topics,
            max_iter=self.max_iter,
            random_state=self.random_state,
            learning_method='online'
        )
        self.lda_model.fit(doc_term_matrix)
        logger.info(f"Fitted LDA with {self.n_topics} topics")
        return self
    
    def get_topics(self, n_words: int = 10) -> Dict[int, List[Tuple[str, float]]]:
        """
        Get top words for each topic.
        
        Args:
            n_words: Number of top words per topic
            
        Returns:
            Dictionary mapping topic id to list of (word, weight) tuples
        """
        topics = {}
        for topic_idx, topic in enumerate(self.lda_model.components_):
            top_indices = topic.argsort()[-n_words:][::-1]
            top_words = [
                (self.feature_names[i], topic[i]) 
                for i in top_indices
            ]
            topics[topic_idx] = top_words
        return topics
    
    def transform(self, texts: pd.Series) -> np.ndarray:
        """Get topic distribution for texts."""
        doc_term_matrix = self.count_vectorizer.transform(texts)
        return self.lda_model.transform(doc_term_matrix)


class KeywordExtractor:
    """Extract keywords/keyphrases from text."""
    
    @staticmethod
    def extract_keywords_tfidf(texts: pd.Series, n_keywords: int = 5) -> Dict[int, List[str]]:
        """
        Extract top keywords using TF-IDF.
        
        Args:
            texts: Series of texts
            n_keywords: Number of keywords per document
            
        Returns:
            Dictionary mapping document index to top keywords
        """
        vectorizer = TfidfVectorizer(max_features=1000)
        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        
        keywords = {}
        for idx, doc_idx in enumerate(texts.index):
            # Get top n features for this document
            doc_tfidf = tfidf_matrix[idx].toarray().ravel()
            top_indices = doc_tfidf.argsort()[-n_keywords:][::-1]
            top_keywords = [feature_names[i] for i in top_indices]
            keywords[doc_idx] = top_keywords
        
        return keywords
    
    @staticmethod
    def extract_ngrams(texts: pd.Series, n: int = 2, 
                       top_n: int = 10) -> List[Tuple[str, int]]:
        """
        Extract top n-grams.
        
        Args:
            texts: Series of texts
            n: N-gram size
            top_n: Number of top n-grams to return
            
        Returns:
            List of (ngram, frequency) tuples
        """
        from collections import Counter
        
        ngrams = Counter()
        for text in texts:
            tokens = text.split()
            for i in range(len(tokens) - n + 1):
                ngram = ' '.join(tokens[i:i+n])
                ngrams[ngram] += 1
        
        return ngrams.most_common(top_n)


class FeatureBuilder:
    """Main feature builder combining all methods."""
    
    def __init__(self, method: str = 'tfidf', **kwargs):
        """
        Initialize feature builder.
        
        Args:
            method: Feature extraction method ('tfidf', 'word2vec', 'fasttext')
            **kwargs: Arguments for the chosen method
        """
        self.method = method
        
        if method == 'tfidf':
            self.builder = TfidfFeatureBuilder(**kwargs)
        elif method == 'word2vec':
            self.builder = Word2VecEmbedding(**kwargs)
        elif method == 'fasttext':
            # Will implement if needed
            raise NotImplementedError("FastText not implemented yet")
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.topic_model = None
        self.keywords = None
    
    def fit(self, texts: pd.Series, fit_topics: bool = True):
        """
        Fit feature builder.
        
        Args:
            texts: Series of texts
            fit_topics: Whether to fit topic model
        """
        if self.method == 'tfidf':
            self.builder.fit(texts)
        elif self.method == 'word2vec':
            sentences = [text.split() for text in texts]
            self.builder.fit(sentences)
        
        if fit_topics:
            self.topic_model = TopicModeling(n_topics=5)
            self.topic_model.fit(texts)
        
        return self
    
    def transform(self, texts: pd.Series) -> np.ndarray:
        """Transform texts to features."""
        if self.method == 'tfidf':
            return self.builder.transform(texts)
        elif self.method == 'word2vec':
            sentences = [text.split() for text in texts]
            return self.builder.get_document_embeddings(sentences)
    
    def fit_transform(self, texts: pd.Series) -> np.ndarray:
        """Fit and transform texts to features."""
        self.fit(texts)
        return self.transform(texts)


if __name__ == "__main__":
    sample_texts = pd.Series([
        "this is a great product",
        "excellent quality highly recommend",
        "terrible experience waste of money",
        "good value for money"
    ])
    
    # Test TF-IDF
    builder = FeatureBuilder(method='tfidf')
    features = builder.fit_transform(sample_texts)
    print("TF-IDF Features shape:", features.shape)
    
    # Test topics
    topics = builder.topic_model.get_topics(n_words=3)
    print("Topics:", topics)

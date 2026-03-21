import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from typing import List, Tuple, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RULE_COLUMNS = ['antecedents', 'consequents', 'support', 'confidence', 'lift']


class AssociationRuleMiner:
    """Mine association rules using Apriori algorithm."""
    
    def __init__(self, min_support: float = 0.05, min_confidence: float = 0.6,
                 metric: str = 'lift', min_lift: float = 1.2, max_len: int = 3,
                 max_vocab: int = 500, sample_size: int = 50000):
        """
        Initialize association rule miner.
        
        Args:
            min_support: Minimum support threshold
            min_confidence: Minimum confidence threshold
            metric: Metric for rule evaluation ('lift', 'confidence', etc.)
            min_lift: Minimum lift threshold
            max_len: Maximum itemset length
            max_vocab: Maximum vocabulary size (top-N most frequent words)
            sample_size: Max reviews to use (prevents OOM on large datasets)
        """
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.metric = metric
        self.min_lift = min_lift
        self.max_len = max_len
        self.max_vocab = max_vocab
        self.sample_size = sample_size
        self.frequent_itemsets = None
        self.rules = None
        self.positive_rules = None
        self.negative_rules = None
    
    def _prepare_transactions(self, texts: List[str]) -> List[List[str]]:
        """Convert texts to transactions, limiting to top-vocab words."""
        from collections import Counter
        # Count all word frequencies
        all_words: Counter = Counter()
        raw = []
        for text in texts:
            words = str(text).split()
            raw.append(words)
            all_words.update(words)
        # Keep only top-N words to keep matrix tractable
        top_words = set(w for w, _ in all_words.most_common(self.max_vocab))
        transactions = [[w for w in words if w in top_words] for words in raw]
        return transactions
    
    def fit(self, texts: List[str], min_items: int = 2):
        """
        Fit association rule miner.
        
        Args:
            texts: List of text documents
            min_items: Minimum items per transaction
        """
        import random
        # Sample to avoid OOM on large datasets
        if len(texts) > self.sample_size:
            logger.info(f"Sampling {self.sample_size} from {len(texts)} reviews...")
            texts = random.sample(list(texts), self.sample_size)

        logger.info("Preparing transactions...")
        transactions = self._prepare_transactions(texts)
        
        # Remove transactions that are too small
        transactions = [t for t in transactions if len(t) >= min_items]
        
        logger.info(f"Total transactions: {len(transactions)}, vocab capped at {self.max_vocab}")
        
        # Create binary encoded dataframe (sparse to reduce memory)
        te = TransactionEncoder()
        te_ary = te.fit(transactions).transform(transactions, sparse=True)
        df = pd.DataFrame.sparse.from_spmatrix(te_ary, columns=te.columns_)
        
        logger.info(f"Vocabulary size: {len(df.columns)}")
        
        # Mine frequent itemsets
        logger.info("Mining frequent itemsets...")
        self.frequent_itemsets = apriori(
            df,
            min_support=self.min_support,
            use_colnames=True,
            max_len=self.max_len
        )
        
        logger.info(f"Found {len(self.frequent_itemsets)} frequent itemsets")
        
        # Generate association rules
        if len(self.frequent_itemsets) > 0:
            logger.info("Generating association rules...")
            self.rules = association_rules(
                self.frequent_itemsets,
                metric=self.metric,
                min_threshold=self.min_lift
            )
            
            # Filter by confidence
            self.rules = self.rules[self.rules['confidence'] >= self.min_confidence]
            self.rules = self.rules.sort_values(by='lift', ascending=False)
            
            logger.info(f"Found {len(self.rules)} association rules")
        else:
            logger.warning("No frequent itemsets found")
            self.rules = pd.DataFrame()
        
        return self
    
    def get_top_rules(self, n: int = 10) -> pd.DataFrame:
        """Get top n rules sorted by lift."""
        if self.rules is not None and len(self.rules) > 0:
            return self.rules.head(n)
        if self.rules is not None:
            return self.rules.head(0)
        return pd.DataFrame(columns=RULE_COLUMNS)
    
    def get_rules_for_antecedent(self, antecedent: str) -> pd.DataFrame:
        """Get rules where antecedent contains specific word."""
        if self.rules is None or len(self.rules) == 0:
            if self.rules is not None:
                return self.rules.head(0)
            return pd.DataFrame(columns=RULE_COLUMNS)
        
        mask = self.rules['antecedents'].apply(lambda x: antecedent in x)
        return self.rules[mask].sort_values(by='lift', ascending=False)


class SentimentAssociationAnalyzer:
    """Analyze association rules separately for positive and negative reviews."""
    
    def __init__(self, min_support: float = 0.05, min_confidence: float = 0.6,
                 min_lift: float = 1.2, sentiment_threshold: float = 3.0,
                 max_vocab: int = 500, sample_size: int = 50000):
        """Initialize sentiment-aware association analyzer."""
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.sentiment_threshold = sentiment_threshold
        self.max_vocab = max_vocab
        self.sample_size = sample_size
        self.positive_miner = None
        self.negative_miner = None
    
    def fit(self, texts: List[str], ratings: List[float]):
        """
        Fit miners on positive and negative reviews separately.
        
        Args:
            texts: List of texts
            ratings: List of corresponding ratings
        """
        # Separate positive and negative
        positive_texts = [text for text, rating in zip(texts, ratings) 
                         if rating >= self.sentiment_threshold]
        negative_texts = [text for text, rating in zip(texts, ratings) 
                         if rating < self.sentiment_threshold]
        
        logger.info(f"Positive reviews: {len(positive_texts)}")
        logger.info(f"Negative reviews: {len(negative_texts)}")
        
        # Fit miners
        if len(positive_texts) > 0:
            logger.info("Mining positive reviews...")
            self.positive_miner = AssociationRuleMiner(
                min_support=self.min_support,
                min_confidence=self.min_confidence,
                min_lift=self.min_lift,
                max_vocab=self.max_vocab,
                sample_size=self.sample_size,
            )
            self.positive_miner.fit(positive_texts)
        
        if len(negative_texts) > 0:
            logger.info("Mining negative reviews...")
            self.negative_miner = AssociationRuleMiner(
                min_support=self.min_support,
                min_confidence=self.min_confidence,
                min_lift=self.min_lift,
                max_vocab=self.max_vocab,
                sample_size=self.sample_size,
            )
            self.negative_miner.fit(negative_texts)
        
        return self
    
    def get_positive_rules(self, n: int = 10) -> pd.DataFrame:
        """Get top rules from positive reviews."""
        if self.positive_miner is not None:
            return self.positive_miner.get_top_rules(n)
        return pd.DataFrame(columns=RULE_COLUMNS)
    
    def get_negative_rules(self, n: int = 10) -> pd.DataFrame:
        """Get top rules from negative reviews."""
        if self.negative_miner is not None:
            return self.negative_miner.get_top_rules(n)
        return pd.DataFrame(columns=RULE_COLUMNS)
    
    def get_contrasting_rules(self) -> Dict[str, pd.DataFrame]:
        """
        Get rules that appear in only one sentiment.
        
        Returns:
            Dictionary with 'only_positive' and 'only_negative' rules
        """
        pos_rules = self.get_positive_rules(n=1000)
        neg_rules = self.get_negative_rules(n=1000)
        
        pos_items = set()
        neg_items = set()
        
        if len(pos_rules) > 0:
            for idx, row in pos_rules.iterrows():
                pos_items.add(frozenset(row['antecedents']))
        
        if len(neg_rules) > 0:
            for idx, row in neg_rules.iterrows():
                neg_items.add(frozenset(row['antecedents']))
        
        only_pos = pos_items - neg_items
        only_neg = neg_items - pos_items
        
        return {
            'only_positive': only_pos,
            'only_negative': only_neg
        }


if __name__ == "__main__":
    sample_texts = [
        "great quality good price fast shipping",
        "excellent product highly recommend",
        "poor quality waste of money",
        "terrible experience do not buy",
        "amazing service very satisfied"
    ]
    sample_ratings = [5, 5, 1, 1, 5]
    
    analyzer = SentimentAssociationAnalyzer()
    analyzer.fit(sample_texts, sample_ratings)
    
    print("Positive Rules:")
    print(analyzer.get_positive_rules(5))
    print("\nNegative Rules:")
    print(analyzer.get_negative_rules(5))

import pandas as pd
import numpy as np
import re
import string
import unicodedata
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import nltk
from typing import List, Tuple, Dict
import logging

# Download required NLTK data (with error handling)
def download_nltk_data():
    """Download NLTK data with proper error handling"""
    required_data = [
        ('tokenizers/punkt', 'punkt'),
        ('tokenizers/punkt_tab', 'punkt_tab'),
        ('corpora/stopwords', 'stopwords'),
        ('corpora/wordnet', 'wordnet')
    ]
    
    for resource_path, package_name in required_data:
        try:
            nltk.data.find(resource_path)
        except (LookupError, OSError):
            # Download if not found or corrupted
            try:
                nltk.download(package_name, quiet=True)
            except Exception:
                pass  # Ignore download errors, will fail later if truly needed

# Download on module import
download_nltk_data()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextCleaner:
    """
    Advanced Text Cleaner handling ALL 20 Amazon Review Dataset issues.
    """
    
    # Negation words to KEEP (Issue #18 - critical for sentiment analysis)
    NEGATION_WORDS = {
        'not', 'no', 'never', 'neither', 'nor', 'none', 
        'nobody', 'nothing', 'nowhere', "n't", "dont", 
        "doesn't", "didn't", "won't", "wouldn't", "can't", 
        "couldn't", "shouldn't", "wasn't", "weren't", "isn't", "aren't",
        'barely', 'hardly', 'scarcely', 'seldom'
    }
    
    # Emoji/Emoticon patterns (Issue #7 - preserve sentiment signals)
    EMOJI_PATTERNS = {
        r':\)|:\)\)|:D|:-\)|:\]|=\)': ' <SMILE> ',
        r':\(|:\(\(|:-\(|:\[|=\(': ' <SAD> ',
        r'<3|❤️|♥️': ' <HEART> ',
        r':\||:-\||😐': ' <NEUTRAL> ',
        r':\'?\(|😢|😭': ' <CRY> ',
        r'😂|🤣': ' <LAUGH> ',
        r'😍|🥰': ' <LOVE> ',
        r'😡|😠|🤬': ' <ANGRY> '
    }
    
    # Emphasis patterns (Issue #9 - repeated punctuation)
    EMPHASIS_PATTERNS = {
        r'!{3,}': ' <EXCLAIM_EMPHASIS> ',   # !!! → strong emotion
        r'\?{3,}': ' <QUESTION_EMPHASIS> ', # ??? → confusion/doubt
        r'\.{3,}': ' <ELLIPSIS> ',          # ... → trailing thought
        r'!+\?+|\?+!+': ' <INTERROBANG> '   # !? or ?! → mixed emotion
    }
    
    # Common spelling errors (Issue #17)
    SPELLING_CORRECTIONS = {
        'definently': 'definitely',
        'beleive': 'believe',
        'begining': 'beginning',
        'recieve': 'receive',
        'occured': 'occurred',
        'seperate': 'separate'
    }
    
    # Sarcasm/hedging indicators (Issue #18)
    SARCASM_INDICATORS = [
        'sometimes', 'sort of', 'kind of', 'maybe', 'perhaps',
        'supposedly', 'apparently', 'so-called'
    ]
    
    def __init__(self, min_length: int = 3, max_length: int = 500, 
                 remove_stopwords: bool = True, lemmatize: bool = True,
                 correct_spelling: bool = False):
        """
        Initialize text cleaner handling all 20 dataset issues.
        
        Args:
            min_length: Min tokens to keep review (Issue #12 - very short reviews)
            max_length: Max tokens to keep review (Issue #11 - very long reviews)
            remove_stopwords: Whether to remove stopwords (but keep negations)
            lemmatize: Whether to lemmatize words
            correct_spelling: Whether to fix common spelling errors (Issue #17)
        """
        self.min_length = min_length
        self.max_length = max_length
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.correct_spelling = correct_spelling
        self.lemmatizer = WordNetLemmatizer() if lemmatize else None
        
        # Statistics tracking
        self.stats = {
            'html_removed': 0,
            'code_removed': 0,
            'url_replaced': 0,
            'email_replaced': 0,
            'emoji_converted': 0,
            'emphasis_detected': 0,
            'uppercase_normalized': 0,
            'non_english_detected': 0,
            'very_short_filtered': 0,
            'very_long_truncated': 0
        }
        
        # Load stopwords but KEEP negations (critical for sentiment)
        if remove_stopwords:
            self.stop_words = set(stopwords.words('english')) - self.NEGATION_WORDS
        else:
            self.stop_words = set()
    
    def clean_text(self, text: str, track_stats: bool = False) -> str:
        """
        Complete cleaning pipeline handling ALL 20 Amazon Review issues.
        
        Issues addressed:
        1. CSV complexity - handled by loader (escape, quotes)
        2. Control characters (\n, \r, \t, \f)
        3. HTML tags (<b>, <h1>, etc.)
        4. Code snippets (printf, void, etc.)
        5. Long URLs
        6. Email addresses
        7. Emoji & emoticons (:), :(, etc.)
        8. Special characters ($, %, @, etc.)
        9. Repeated punctuation (!!!, ???)
        10. UPPERCASE emphasis
        11-12. Review length (handled in clean_dataframe)
        13-14. Rating/polarity (handled in clean_dataframe)
        15. Multi-domain vocabulary
        16. Multi-language detection
        17. Spelling errors
        18. Sarcasm/irony indicators
        19. Repetition (very very very)
        20. Whitespace normalization
        
        Args:
            text: Raw text string
            track_stats: Whether to update statistics
            
        Returns:
            Cleaned text string
        """
        if pd.isna(text) or not isinstance(text, str) or len(text.strip()) == 0:
            return ""
        
        # Issue #16: Detect non-English content
        non_english_ratio = sum(1 for c in text if ord(c) > 127) / max(len(text), 1)
        if non_english_ratio > 0.3 and track_stats:
            self.stats['non_english_detected'] += 1
        
        # Step 4: Unicode normalization (NFKC - Compatibility Composition)
        # Converts special quotes, dashes, etc. to standard ASCII
        text = unicodedata.normalize('NFKC', text)
        
        # Issue #3: Remove HTML tags
        html_count = len(re.findall(r'<[^>]+>', text))
        if html_count > 0 and track_stats:
            self.stats['html_removed'] += html_count
        text = re.sub(r'<[^>]+>', '', text)
        
        # Issue #4: Remove code snippets (preserve sentiment, remove noise)
        code_patterns = [
            r'```[\s\S]*?```',  # Markdown code blocks
            r'`[^`]+`',  # Inline code
            r'\b(function|var|const|let|def|class|import|printf|return|void|sizeof)\s*\([^\)]*\)',
            r'\{[\s\S]*?\}',  # Code blocks
            r'\b(FILE|int|char|float|double)\s*\*?\s+\w+\s*[\[\(]'  # C declarations
        ]
        code_found = False
        for pattern in code_patterns:
            if re.search(pattern, text):
                code_found = True
                text = re.sub(pattern, ' <CODE> ', text)
        if code_found and track_stats:
            self.stats['code_removed'] += 1
        
        # Issue #2: Normalize control characters (preserve sentence structure)
        text = re.sub(r'[\n\r\f\t]+', ' ', text)
        
        # Issue #5: Normalize URLs (very long URLs)
        url_count = len(re.findall(r'http[s]?://\S+|www\.\S+', text))
        if url_count > 0 and track_stats:
            self.stats['url_replaced'] += url_count
        text = re.sub(r'http[s]?://\S+|www\.\S+', ' <URL> ', text)
        
        # Issue #6: Normalize Emails
        email_count = len(re.findall(r'\S+@\S+\.\S+', text))
        if email_count > 0 and track_stats:
            self.stats['email_replaced'] += email_count
        text = re.sub(r'\S+@\S+\.\S+', ' <EMAIL> ', text)
        
        # Issue #10: Detect UPPERCASE emphasis (before lowercasing)
        uppercase_words = re.findall(r'\b[A-Z]{2,}\b', text)
        if len(uppercase_words) > 2 and track_stats:  # More than 2 ALL CAPS words
            self.stats['uppercase_normalized'] += 1
        # Convert to lowercase but mark emphasis
        for word in uppercase_words:
            if len(word) >= 4:  # GREAT, LOVE, etc.
                text = text.replace(word, f'{word.lower()} <CAPS_EMPHASIS> ')
        
        # Issue #7: Handle emoji & emoticons (BEFORE final lowercase!)
        emoji_found = False
        for pattern, replacement in self.EMOJI_PATTERNS.items():
            if re.search(pattern, text):
                emoji_found = True
                text = re.sub(pattern, replacement, text)
        if emoji_found and track_stats:
            self.stats['emoji_converted'] += 1
        
        # Issue #9: Handle repeated punctuation (BEFORE lowercase!)
        emphasis_found = False
        for pattern, replacement in self.EMPHASIS_PATTERNS.items():
            if re.search(pattern, text):
                emphasis_found = True
                text = re.sub(pattern, replacement, text)
        if emphasis_found and track_stats:
            self.stats['emphasis_detected'] += 1
        
        # Step 10: Lowercase (after emoji & emphasis detection BUT BEFORE token protection)
        text = text.lower()
        
        # Issue #17: Basic spelling correction (optional)
        if self.correct_spelling:
            for wrong, correct in self.SPELLING_CORRECTIONS.items():
                text = re.sub(rf'\b{wrong}\b', correct, text)
        
        # Issue #19: Handle repetition (very very very → very <repeat>)
        # Detect word repeated 3+ times
        text = re.sub(r'\b(\w+)(\s+\1){2,}\b', r'\1 <repeat>', text)
        
        # Step 11: Remove special characters
        # Issue #8: Remove special chars but preserve important markers
        # NOW protect special tokens (after lowercase so tokens are lowercase too)
        token_map = {}
        counter = 0
        for token in re.findall(r'<[a-z_]+>', text):
            placeholder = f'zzztoken{counter}zzzz'  # lowercase to match
            text = text.replace(token, placeholder, 1)
            token_map[placeholder] = token
            counter += 1
        
        # Now remove special chars but KEEP all letters (for placeholder)
        # Only remove: punctuation except ! and ?, special symbols
        text = re.sub(r'[^\w\s!?]', ' ', text)  # \w = [a-zA-Z0-9_]
        
        # Restore special tokens
        for placeholder, token in token_map.items():
            text = text.replace(placeholder, token)
        
        # Issue #20: Normalize whitespace (multiple spaces → single space)
        text = re.sub(r'\s+', ' ', text).strip()
        
        if len(text) == 0:
            return ""
        
        # Step 13: Tokenization
        tokens = word_tokenize(text)
        
        # Fix: word_tokenize splits <token> into ['<', 'token', '>']
        # Need to merge them back
        fixed_tokens = []
        i = 0
        while i < len(tokens):
            if tokens[i] == '<' and i + 2 < len(tokens) and tokens[i + 2] == '>':
                # Merge <token>
                fixed_tokens.append(f'<{tokens[i + 1]}>')
                i += 3
            else:
                fixed_tokens.append(tokens[i])
                i += 1
        tokens = fixed_tokens
        
        # Issue #18: Flag potential sarcasm/hedging
        has_sarcasm_indicator = any(word in tokens for word in self.SARCASM_INDICATORS)
        if has_sarcasm_indicator:
            tokens.append('<hedging>')  # Weak signal for classifiers
        
        # Step 14: Stopword removal (KEEP negations - critical for sentiment!)
        if self.remove_stopwords:
            tokens = [
                t for t in tokens 
                if t not in self.stop_words 
                or t in self.NEGATION_WORDS
                or t.startswith('<')  # Keep all special tokens
            ]
        
        # Filter very short tokens (but keep special tokens, emphasis, negations)
        tokens = [
            t for t in tokens 
            if len(t) >= 2 or t in ['!', '?'] or t.startswith('<')
        ]
        
        # Step 15: Lemmatization (but preserve special tokens)
        if self.lemmatize and self.lemmatizer:
            tokens = [
                self.lemmatizer.lemmatize(t) if not t.startswith('<') else t
                for t in tokens
            ]
        
        # Issue #11: Handle very long reviews (truncate if needed)
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
            tokens.append('<TRUNCATED>')
        
        return ' '.join(tokens)
    
    def clean_texts(self, texts: pd.Series) -> pd.Series:
        """
        Clean multiple texts in batch.
        
        Args:
            texts: Series of text strings
            
        Returns:
            Series of cleaned texts
        """
        logger.info(f"🧹 Cleaning {len(texts)} texts with 17-step pipeline...")
        cleaned = texts.apply(self.clean_text)
        
        # Report cleaning statistics
        orig_non_empty = (texts.str.len() > 0).sum()
        clean_non_empty = (cleaned.str.len() > 0).sum()
        removed = orig_non_empty - clean_non_empty
        
        if removed > 0:
            logger.warning(f"  ⚠️  {removed} texts became empty after cleaning")
        
        return cleaned
    
    def clean_dataframe(self, df: pd.DataFrame, 
                        title_col: str = 'title', 
                        text_col: str = 'text',
                        label_col: str = 'polarity') -> pd.DataFrame:
        """
        Clean entire dataframe with full 17-step pipeline.
        
        Args:
            df: Input dataframe
            title_col: Name of title column (optional)
            text_col: Name of text/review column
            label_col: Name of label column (polarity: 1=negative, 2=positive)
            
        Returns:
            Cleaned dataframe with new columns:
            - full_text: Combined title + text
            - cleaned_text: Cleaned version
            - sentiment: 0 or 1
            - sentiment_label: 'negative' or 'positive'
            - token_count: Number of tokens
        """
        df = df.copy()
        
        print("\n" + "="*70)
        print("🔧 DATA CLEANING & PREPROCESSING PIPELINE (17 STEPS)")
        print("="*70)
        
        # Step 1: Check structure
        print(f"\n📊 Step 1: Original Data Structure")
        print(f"  - Shape: {df.shape}")
        print(f"  - Columns: {df.columns.tolist()}")
        print(f"  - Null values:\n{df.isnull().sum().to_dict()}")
        
        # Step 2: Combine title + text into full_text
        print(f"\n📝 Step 2: Combining Text Fields")
        if title_col in df.columns and text_col in df.columns:
            df['full_text'] = df[title_col].fillna('') + ' ' + df[text_col].fillna('')
            print(f"  ✓ Combined '{title_col}' + '{text_col}' → 'full_text'")
        elif text_col in df.columns:
            df['full_text'] = df[text_col].fillna('')
            print(f"  ✓ Using '{text_col}' as 'full_text'")
        else:
            raise ValueError(f"Required column '{text_col}' not found")
        
        # Step 3: Normalize labels (1→0, 2→1)
        print(f"\n🏷️  Step 3: Label Normalization")
        if label_col in df.columns:
            # Polarity: 1=negative, 2=positive
            df['sentiment'] = df[label_col].map({1: 0, 2: 1})
            df['sentiment_label'] = df['sentiment'].map({0: 'negative', 1: 'positive'})
            
            label_dist = df['sentiment_label'].value_counts()
            print(f"  ✓ Mapped: 1→negative, 2→positive")
            print(f"  - Distribution:")
            for label, count in label_dist.items():
                print(f"    {label}: {count} ({count/len(df)*100:.1f}%)")
        
        # Steps 4-15: Clean text
        print(f"\n🧹 Steps 4-15: Text Cleaning Pipeline")
        print("  4. Unicode normalization (NFKC)")
        print("  5. Remove HTML tags")
        print("  6. Remove code snippets → <CODE>")
        print("  7. Control chars → spaces")
        print("  8. URL/Email → <URL>/<EMAIL>")
        print("  9. Emoji → sentiment tokens")
        print("  10. Lowercase")
        print("  11. Remove special chars (keep !?)")
        print("  12. Normalize whitespace")
        print("  13. Tokenization")
        print("  14. Stopword removal (keep negations!)")
        print("  15. Lemmatization")
        
        df['cleaned_text'] = self.clean_texts(df['full_text'])
        
        # Step 16: Filter by token count
        print(f"\n📏 Step 16: Token Length Filtering")
        df['token_count'] = df['cleaned_text'].str.split().str.len()
        
        print(f"  - Token count stats BEFORE filtering:")
        print(f"    Mean: {df['token_count'].mean():.1f}")
        print(f"    Median: {df['token_count'].median():.1f}")
        print(f"    Min: {df['token_count'].min()}")
        print(f"    Max: {df['token_count'].max()}")
        
        before_filter = len(df)
        df = df[df['token_count'] >= self.min_length].copy()
        after_filter = len(df)
        removed = before_filter - after_filter
        
        if removed > 0:
            print(f"  ⚠️  Removed {removed} reviews with < {self.min_length} tokens ({removed/before_filter*100:.1f}%)")
        else:
            print(f"  ✓ All reviews have ≥ {self.min_length} tokens")
        
        # Step 17: Post-cleaning statistics
        print(f"\n📈 Step 17: Post-Cleaning Statistics")
        print(f"  - Final shape: {df.shape}")
        print(f"  - Token count stats:")
        print(f"    Mean: {df['token_count'].mean():.1f}")
        print(f"    Median: {df['token_count'].median():.1f}")
        print(f"    Min: {df['token_count'].min()}")
        print(f"    Max: {df['token_count'].max()}")
        
        if 'sentiment_label' in df.columns:
            print(f"\n  - Final class balance:")
            for label, count in df['sentiment_label'].value_counts().items():
                print(f"    {label}: {count} ({count/len(df)*100:.1f}%)")
        
        print("\n" + "="*70)
        print("✅ CLEANING PIPELINE COMPLETED")
        print("="*70 + "\n")
        
        return df


class DataCleaner:
    """Clean and prepare data for analysis with 17-step pipeline."""
    
    def __init__(self, min_length: int = 3):
        """
        Initialize data cleaner.
        
        Args:
            min_length: Minimum number of tokens to keep review
        """
        self.text_cleaner = TextCleaner(
            min_length=min_length,
            remove_stopwords=True, 
            lemmatize=True
        )
    
    def clean_data(self, df: pd.DataFrame, 
                   text_column: str = 'text',
                   title_column: str = 'title',
                   rating_column: str = 'polarity') -> pd.DataFrame:
        """
        Clean data with full 17-step pipeline.
        
        This method provides backward compatibility with the old interface
        but uses the new comprehensive cleaning pipeline.
        
        Args:
            df: Input dataframe
            text_column: Name of column containing text/reviews
            title_column: Name of column containing titles (optional)
            rating_column: Name of column containing ratings/polarity (1 or 2)
            
        Returns:
            Cleaned dataframe with additional columns:
            - full_text: Combined title + text
            - cleaned_text: Fully cleaned text
            - sentiment: 0 or 1
            - sentiment_label: 'negative' or 'positive'
            - token_count: Number of tokens
        """
        return self.text_cleaner.clean_dataframe(
            df, 
            title_col=title_column,
            text_col=text_column,
            label_col=rating_column
        )
    
    def get_sentiment_label(self, rating: float, threshold: float = None) -> str:
        """
        Convert rating to sentiment label.
        Rating 1 = negative (harsh criticism)
        Rating 2 = positive (high praise)
        
        Args:
            rating: Rating value (1 or 2)
            threshold: Deprecated parameter, kept for compatibility
            
        Returns:
            'positive' or 'negative'
        """
        # Direct mapping: 1 = negative, 2 = positive
        return 'positive' if rating == 2 else 'negative'
    
    def add_sentiment_column(self, df: pd.DataFrame, rating_column: str, 
                            threshold: float = None) -> pd.DataFrame:
        """
        Add sentiment column based on ratings.
        Rating 1 = negative, Rating 2 = positive
        
        Note: This is now handled automatically in clean_data().
        Kept for backward compatibility.
        
        Args:
            df: Input dataframe
            rating_column: Name of column containing ratings (1 or 2)
            threshold: Deprecated parameter, kept for compatibility
            
        Returns:
            Dataframe with added sentiment column
        """
        if 'sentiment' not in df.columns:
            df = df.copy()
            df['sentiment'] = df[rating_column].apply(
                lambda x: self.get_sentiment_label(x)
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

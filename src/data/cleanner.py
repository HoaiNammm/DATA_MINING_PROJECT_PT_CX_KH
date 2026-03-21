"""
Amazon Review Text Cleaning Pipeline
Handles 20 real-world text quality issues for sentiment analysis.

Issues handled:
  1  CSV complex chars          6  Emoji/Emoticons        11 Very long reviews
  2  Control chars (\n\r\t)     7  Special chars           12 Very short reviews
  3  HTML tags                  8  Repeated punctuation    13-14 Rating/polarity
  4  Code snippets              9  UPPERCASE emphasis      15 Multi-domain vocab
  5  URLs & Emails             10  Spelling errors         16-20 Language/sarcasm/repeat
"""
import pandas as pd
import numpy as np
import re
import unicodedata
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import nltk
from typing import Optional, Dict
import logging

# Download required NLTK data
for _resource, _pkg in [
    ('tokenizers/punkt',    'punkt'),
    ('tokenizers/punkt_tab','punkt_tab'),
    ('corpora/stopwords',   'stopwords'),
    ('corpora/wordnet',     'wordnet'),
]:
    try:
        nltk.data.find(_resource)
    except LookupError:
        nltk.download(_pkg, quiet=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



# ============================================================
# Constants
# ============================================================

# Issue 7 — Emoji / Emoticon mappings
EMOTICON_MAP = {
    r':\)+|:-\)+|=\)+': ' <smile> ',
    r':\(+|:-\(+|=\(+': ' <sad> ',
    r'<3':              ' <heart> ',
    r'😂|:D|:-D':       ' <laugh> ',
    r'😍|😻':           ' <love> ',
    r'😡|😠|>:\(':      ' <angry> ',
    r'😊|🙂':           ' <smile> ',
    r'😢|😭|😞':        ' <sad> ',
    r'❤️|💕|💖':        ' <heart> ',
}

# Issue 8/9 — Emphasis punctuation patterns (order matters)
EMPHASIS_PATTERNS = [
    (r'[!?]{2,}',          lambda m: ' <interrobang> ' if '!' in m.group() and '?' in m.group()
                                     else (' <exclaim_emphasis> ' if '!' in m.group()
                                           else ' <question_emphasis> ')),
    (r'\.{3,}',            ' <ellipsis> '),
]

# Issue 17 — Common spelling corrections (curated subset)
SPELLING_CORRECTIONS: Dict[str, str] = {
    'definently': 'definitely', 'definately': 'definitely', 'definitly': 'definitely',
    'beleive': 'believe', 'recieve': 'receive', 'acheive': 'achieve',
    'begining': 'beginning', 'occured': 'occurred', 'seperate': 'separate',
    'wierd': 'weird', 'freind': 'friend', 'embarass': 'embarrass',
    'privelege': 'privilege', 'neccessary': 'necessary', 'accomodate': 'accommodate',
    'existance': 'existence', 'independance': 'independence', 'recomend': 'recommend',
    'knowlege': 'knowledge', 'experienc': 'experience', 'realy': 'really',
    'alot': 'a lot', 'cant': "can't", 'wont': "won't", 'dont': "don't",
    'doesnt': "doesn't", 'didnt': "didn't", 'isnt': "isn't", 'wasnt': "wasn't",
    'arent': "aren't", 'couldnt': "couldn't", 'wouldnt': "wouldn't",
    'shouldnt': "shouldn't", 'havent': "haven't", 'hasnt': "hasn't",
}

# Issue 18 — Sarcasm / hedging indicators
SARCASM_INDICATORS = {
    'maybe', 'perhaps', 'supposedly', 'apparently', 'supposedly',
    'somehow', 'whatever', 'anyway', 'supposedly', 'questionable',
    'interesting', 'unique', 'special', 'different', 'sure', 'right',
    'obviously', 'clearly', 'totally', 'absolutely', 'definitely',
}

# Negation words — must survive stopword removal (Issue 17/sentiment)
NEGATION_WORDS = {
    'no', 'not', 'never', 'neither', 'nor', "n't",
    "don't", "doesn't", "didn't", "won't", "wouldn't",
    "can't", "couldn't", "shouldn't", "haven't", "hasn't",
    "isn't", "wasn't", "weren't", "aren't",
}


# ============================================================
# TextCleaner
# ============================================================

class TextCleaner:
    """
    Full 20-issue text cleaning pipeline for Amazon-style reviews.

    Parameters
    ----------
    min_length : int        Filter out cleaned texts shorter than this many tokens.
    max_length : int        Truncate texts longer than this many tokens.
    remove_stopwords : bool Remove stopwords (negations are always preserved).
    lemmatize : bool        Lemmatize tokens.
    correct_spelling : bool Apply spelling correction dictionary.
    """

    def __init__(
        self,
        min_length: int = 3,
        max_length: int = 500,
        remove_stopwords: bool = True,
        lemmatize: bool = True,
        correct_spelling: bool = False,
    ):
        self.min_length = min_length
        self.max_length = max_length
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.correct_spelling = correct_spelling

        self.stop_words = (
            set(stopwords.words('english')) - NEGATION_WORDS
            if remove_stopwords else set()
        )
        self.lemmatizer = WordNetLemmatizer() if lemmatize else None

        # Statistics counters
        self.stats: Dict[str, int] = {
            'html_removed':         0,
            'code_removed':         0,
            'url_replaced':         0,
            'email_replaced':       0,
            'emoji_converted':      0,
            'emphasis_detected':    0,
            'uppercase_normalized': 0,
            'non_english_detected': 0,
            'spelling_corrected':   0,
            'sarcasm_flagged':      0,
            'repetition_flagged':   0,
            'truncated':            0,
            'filtered_short':       0,
        }

    def reset_stats(self):
        for k in self.stats:
            self.stats[k] = 0

    def _encode_special_tokens(self, text: str, pattern) -> tuple:
        """Replace <token> with SPTKN_token placeholder; return (text, restore_map)."""
        restore = {}
        def _replace(m):
            placeholder = f'SPTKN{m.group(1).replace("_", "X")}'
            restore[placeholder] = f'<{m.group(1)}>'
            return placeholder
        return pattern.sub(_replace, text), restore

    # ----------------------------------------------------------
    # Public API
    # ----------------------------------------------------------

    def clean_text(self, text: str, track_stats: bool = False) -> str:
        """
        Run the full 20-issue pipeline on a single text string.
        Returns cleaned text or empty string if too short after cleaning.
        """
        if not isinstance(text, str) or not text.strip():
            return ''

        # ── Issue 2: Control characters ──────────────────────
        text = re.sub(r'[\r\n\t\f\v]+', ' ', text)

        # ── Issue 16: Non-English detection ──────────────────
        non_ascii = sum(1 for c in text if ord(c) > 127)
        if non_ascii / max(len(text), 1) > 0.15:
            if track_stats:
                self.stats['non_english_detected'] += 1

        # ── Issue 7: Emoji / Emoticons ────────────────────────
        for pattern, replacement in EMOTICON_MAP.items():
            new_text, n = re.subn(pattern, replacement, text)
            if track_stats and n:
                self.stats['emoji_converted'] += n
            text = new_text

        # ── Issue 3: HTML tags ────────────────────────────────
        n_html = len(re.findall(r'<[^>]+>', text))
        text = re.sub(r'<[^>]+>', ' ', text)
        if track_stats and n_html:
            self.stats['html_removed'] += n_html

        # ── Issue 4: Code snippets ────────────────────────────
        code_pattern = r'((?:printf|scanf|cout|cin|def |int |float |void |return |import |class )\s*\([^)]*\)|`[^`]+`|\{[^}]+\})'
        n_code, _ = len(re.findall(code_pattern, text)), None
        text = re.sub(code_pattern, ' <code> ', text)
        if track_stats and n_code:
            self.stats['code_removed'] += n_code

        # ── Issue 5: URLs ─────────────────────────────────────
        url_pat = r'https?://\S+|www\.\S+|ftp://\S+'
        n_url = len(re.findall(url_pat, text))
        text = re.sub(url_pat, ' <url> ', text)
        if track_stats and n_url:
            self.stats['url_replaced'] += n_url

        # ── Issue 5: Emails ───────────────────────────────────
        email_pat = r'[\w.+-]+@[\w-]+\.[a-zA-Z]+'
        n_email = len(re.findall(email_pat, text))
        text = re.sub(email_pat, ' <email> ', text)
        if track_stats and n_email:
            self.stats['email_replaced'] += n_email

        # ── Issue 10: UPPERCASE emphasis ─────────────────────
        def _caps_replace(m):
            word = m.group(0)
            return word.lower() + ' <caps_emphasis>'
        orig = text
        text = re.sub(r'\b[A-Z]{2,}\b', _caps_replace, text)
        if track_stats and text != orig:
            self.stats['uppercase_normalized'] += 1

        # Lowercase everything remaining
        text = text.lower()

        # ── Issue 9: Repeated punctuation ─────────────────────
        for pattern, replacement in EMPHASIS_PATTERNS:
            if callable(replacement):
                new_text, n = re.subn(pattern, replacement, text)
            else:
                new_text, n = re.subn(pattern, replacement, text)
            if track_stats and n:
                self.stats['emphasis_detected'] += n
            text = new_text

        # ── Issue 17: Spelling correction ─────────────────────
        if self.correct_spelling:
            words = text.split()
            corrected = []
            for w in words:
                if w in SPELLING_CORRECTIONS:
                    corrected.append(SPELLING_CORRECTIONS[w])
                    if track_stats:
                        self.stats['spelling_corrected'] += 1
                else:
                    corrected.append(w)
            text = ' '.join(corrected)

        # ── Issue 8: Special characters (keep ! ? letters digits spaces and tokens) ─
        # Protect already-inserted special tokens
        text = re.sub(r'[^a-z0-9\s!?<>_]', ' ', text)

        # ── Issue 19: Word repetition ─────────────────────────
        rep_pat = r'\b(\w+)(\s+\1){2,}\b'
        n_rep = len(re.findall(rep_pat, text))
        text = re.sub(rep_pat, r'<repeat>', text)
        if track_stats and n_rep:
            self.stats['repetition_flagged'] += n_rep

        # ── Issue 18: Sarcasm / hedging detection ─────────────
        tokens_raw = text.split()
        has_hedge = any(t in SARCASM_INDICATORS for t in tokens_raw)
        if has_hedge:
            text = text + ' <hedging>'
            if track_stats:
                self.stats['sarcasm_flagged'] += 1

        # ── Issue 20: Irregular whitespace ───────────────────
        text = re.sub(r'\s+', ' ', text).strip()

        # ── Protect special tokens from word_tokenize splitting ──
        # Replace <token_name> with __SPTKN_token_name__ temporarily
        special_token_pat = re.compile(r'<([a-z][a-z0-9_]*)>')
        text, _placeholders = self._encode_special_tokens(text, special_token_pat)

        # ── Tokenize ──────────────────────────────────────────
        try:
            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()

        # ── Restore special tokens ────────────────────────────
        tokens = [_placeholders.get(t, t) for t in tokens]

        # ── Stopword removal (keep negations & special tokens) ─
        if self.remove_stopwords:
            tokens = [
                t for t in tokens
                if t in NEGATION_WORDS
                or t.startswith('<')   # preserve special tokens
                or t not in self.stop_words
            ]

        # ── Filter short tokens (length ≥ 2 or special token) ─
        tokens = [t for t in tokens if len(t) >= 2 or t.startswith('<')]

        # ── Lemmatize ─────────────────────────────────────────
        if self.lemmatize and self.lemmatizer:
            tokens = [
                self.lemmatizer.lemmatize(t) if not t.startswith('<') else t
                for t in tokens
            ]

        # ── Issue 11: Truncate very long reviews ──────────────
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length] + ['<truncated>']
            if track_stats:
                self.stats['truncated'] += 1

        # ── Issue 12: Filter very short reviews ───────────────
        if len(tokens) < self.min_length:
            if track_stats:
                self.stats['filtered_short'] += 1
            return ''

        return ' '.join(tokens)

    def clean_texts(self, texts: pd.Series) -> pd.Series:
        """Vectorised clean over a pandas Series."""
        logger.info(f"Cleaning {len(texts)} texts (20-issue pipeline)...")
        return texts.apply(lambda t: self.clean_text(t, track_stats=True))


# ============================================================
# DataCleaner
# ============================================================

class DataCleaner:
    """
    End-to-end DataFrame cleaner for Amazon-style review datasets.

    Output columns added to the DataFrame:
        full_text       - title + ' ' + text (raw concatenation)
        cleaned_text    - result of 20-issue TextCleaner pipeline
        sentiment       - 0 (negative) or 1 (positive)
        sentiment_label - 'negative' or 'positive'
        token_count     - number of whitespace-separated tokens in cleaned_text
    """

    def __init__(self, min_length: int = 3, max_length: int = 500,
                 correct_spelling: bool = False):
        self.text_cleaner = TextCleaner(
            min_length=min_length,
            max_length=max_length,
            remove_stopwords=True,
            lemmatize=True,
            correct_spelling=correct_spelling,
        )

    # ----------------------------------------------------------
    def clean_data(
        self,
        df: pd.DataFrame,
        text_column: str = 'text',
        title_column: Optional[str] = 'title',
        rating_column: Optional[str] = 'rating',
    ) -> pd.DataFrame:
        """
        Clean and enrich a review DataFrame.

        Parameters
        ----------
        df            : Input DataFrame (will not be mutated).
        text_column   : Column with review body text.
        title_column  : Column with review title (optional).
        rating_column : Column with numeric rating / polarity label.

        Returns
        -------
        Cleaned DataFrame with added output columns.
        """
        df = df.copy()

        # ── Step 1: Drop rows with no text ────────────────────
        if text_column and text_column in df.columns:
            df[text_column] = df[text_column].fillna('').astype(str)
            df = df[df[text_column].str.strip() != '']
        else:
            text_column = df.columns[0]  # fallback

        # ── Step 2: Build full_text (title + body) ─────────────
        if title_column and title_column in df.columns:
            df['full_text'] = (
                df[title_column].fillna('').astype(str)
                + ' '
                + df[text_column].fillna('').astype(str)
            ).str.strip()
        else:
            df['full_text'] = df[text_column].astype(str)

        # ── Step 3: Run 20-issue cleaning pipeline ────────────
        self.text_cleaner.reset_stats()
        logger.info("Running 20-issue cleaning pipeline...")
        df['cleaned_text'] = self.text_cleaner.clean_texts(df['full_text'])

        # Remove rows where cleaned_text is empty after filtering
        df = df[df['cleaned_text'].str.strip() != ''].copy()

        # ── Step 4: Normalise rating / polarity ───────────────
        # Issues 13-14: dataset uses 1=negative, 2=positive (polarity)
        # Normalise to 0/1 integers
        if rating_column and rating_column in df.columns:
            df[rating_column] = pd.to_numeric(df[rating_column], errors='coerce')
            df = df[df[rating_column].notnull()].copy()
            df[rating_column] = df[rating_column].astype(int)

            # Map polarity: 1→0 (negative), 2→1 (positive)
            # Also support 5-star: 1-2→0, 4-5→1, 3→drop or neutral
            unique_ratings = sorted(df[rating_column].unique())
            if set(unique_ratings).issubset({1, 2}):
                # Amazon polarity dataset (1=neg, 2=pos)
                df['sentiment'] = df[rating_column].map({1: 0, 2: 1})
            elif max(unique_ratings) <= 5:
                # 5-star: 1-2 → 0, 4-5 → 1, 3 → keep as neutral (0.5 → cast to int=0 fine)
                def _star_to_sentiment(r):
                    if r <= 2:
                        return 0
                    elif r >= 4:
                        return 1
                    else:
                        return -1  # neutral / ambiguous
                df['sentiment'] = df[rating_column].apply(_star_to_sentiment)
                df = df[df['sentiment'] != -1].copy()
            else:
                # Binary already or unknown — keep as-is, clamp to 0/1
                df['sentiment'] = (df[rating_column] > df[rating_column].median()).astype(int)

            df['sentiment_label'] = df['sentiment'].map({0: 'negative', 1: 'positive'})
        else:
            df['sentiment'] = -1
            df['sentiment_label'] = 'unknown'

        # ── Step 5: Token count ───────────────────────────────
        df['token_count'] = df['cleaned_text'].str.split().str.len()

        logger.info(f"Cleaned data shape: {df.shape}")
        logger.info(f"Cleaning stats: {self.text_cleaner.stats}")
        return df

    # ----------------------------------------------------------
    # Legacy helpers (kept for backward compatibility)
    # ----------------------------------------------------------

    def get_sentiment_label(self, rating: float, threshold: float = 3.0) -> str:
        return 'positive' if rating >= threshold else 'negative'

    def add_sentiment_column(self, df: pd.DataFrame, rating_column: str,
                             threshold: float = 3.0) -> pd.DataFrame:
        df = df.copy()
        df['sentiment'] = df[rating_column].apply(
            lambda x: self.get_sentiment_label(x, threshold)
        )
        return df


# ============================================================
# Quick self-test
# ============================================================

if __name__ == '__main__':
    cleaner = TextCleaner(min_length=3, max_length=500, correct_spelling=True)

    tests = [
        ("Control chars",      "Great\nproduct\r\n\twith\fgood\tquality"),
        ("HTML tags",          "<b>GREAT</b> product <h1>Amazing</h1>"),
        ("Code snippets",      "Review: printf('%f', sizeof f); not good"),
        ("URLs & Emails",      "Visit http://74.125.47.132/ Contact user@mail.com"),
        ("Emoji & Emoticons",  "Great product :) :)) Love it <3"),
        ("Repeated punct",     "What????? This is terrible!!!! Really..."),
        ("UPPERCASE",          "This is GREAT and AMAZING product LOVE it"),
        ("Spelling",           "I definently beleive this is begining"),
        ("Sarcasm",            "Sometimes helpful but maybe not complete"),
        ("Repetition",         "very very very good product"),
        ("Complex mix",        "GREAT product!!! :) Visit http://amazon.com I don't like HTML <b>tags</b>"),
    ]

    print(f"{'─'*60}")
    print(f"{'Input':<35} → Output")
    print(f"{'─'*60}")
    for name, text in tests:
        result = cleaner.clean_text(text, track_stats=True)
        print(f"[{name}]")
        print(f"  IN : {text[:70]}")
        print(f"  OUT: {result}")
        print()

    print("Statistics:", cleaner.stats)

    # DataFrame test
    print("\n── DataFrame test ──")
    dc = DataCleaner(min_length=3)
    sample = pd.DataFrame({
        'rating': [2, 1, 2, 1],
        'title':  ['Great!', 'Terrible', 'Love it', 'Waste of money'],
        'text':   [
            'AMAZING product!!! :) Visit http://amazon.com',
            "Terrible experience, don't buy this <b>junk</b>",
            'very very very good quality definently recommend',
            'What????? This is terrible!!!! really bad',
        ],
    })
    result_df = dc.clean_data(sample, text_column='text', title_column='title', rating_column='rating')
    print(result_df[['cleaned_text', 'sentiment', 'sentiment_label', 'token_count']])

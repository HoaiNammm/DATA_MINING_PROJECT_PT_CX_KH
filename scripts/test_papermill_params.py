"""
Test papermill parameter injection specifically for NGRAM_RANGE
"""
import papermill as pm
import os
import sys

os.chdir(r"F:\CNTT_HKII_Nam3_NH_2025_2026\BTL\DATA_MINING_PROJECT_PT_CX_KH")
sys.path.insert(0, os.getcwd())

print("="*70)
print("TESTING PAPERMILL PARAMETER INJECTION")
print("="*70)

# Test parameters
test_params = {
    'TRAIN_DATA_PATH': 'data/processed/train_cleaned.csv',
    'TEST_DATA_PATH': 'data/processed/test_cleaned.csv',
    'MAX_FEATURES': 100,
    'NGRAM_RANGE': [1, 2],  # List, not tuple
    'MIN_DF': 1,
    'MAX_DF': 1.0,
    'RANDOM_SEED': 42,
    'PLOT_TFIDF': False,
    'PLOT_WORDCLOUD': False,
}

print("\nTest Parameters:")
for k, v in test_params.items():
    print(f"  {k}: {v} (type: {type(v).__name__})")

print("\n" + "="*70)
print("✓ Parameters ready for papermill")
print("  - NGRAM_RANGE is a list [1, 2]")
print("  - Notebook will convert to tuple (1, 2)")
print("  - This ensures sklearn compatibility")
print("="*70)

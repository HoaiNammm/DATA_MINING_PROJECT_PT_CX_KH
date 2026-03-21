"""
Sentiment Analysis Pipeline Runner
Run all notebooks in sequence with papermill
"""
import papermill as pm
import os
from datetime import datetime

# Change to project root directory
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"Working directory: {os.getcwd()}")

# Create output directory
os.makedirs("notebooks/runs", exist_ok=True)

print("="*70)
print("SENTIMENT ANALYSIS PIPELINE")
print("="*70)
print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*70)

# ============================================================================
# 1. EDA - Exploratory Data Analysis
# ============================================================================
print("\n[1/6] 📊 Running EDA...")
pm.execute_notebook(
    "notebooks/01_eda.ipynb",
    "notebooks/runs/01_eda_run.ipynb",
    parameters=dict(
        DATA_PATH="data/raw/train.csv",
        TEST_PATH="data/raw/test.csv",
        OUTPUT_DIR="outputs",
        FIGURES_DIR="outputs/figures",
        RANDOM_SEED=42,
        SAMPLE_SIZE=50000,  # set None for full data
    ),
    kernel_name="python3",
)
print("✓ EDA completed")

# ============================================================================
# 2. Preprocessing & Feature Engineering
# ============================================================================
print("\n[2/6] 🔧 Running Preprocessing & Feature Engineering...")
pm.execute_notebook(
    "notebooks/02_preprocess_feature.ipynb",
    "notebooks/runs/02_preprocess_feature_run.ipynb",
    parameters=dict(
        TRAIN_DATA_PATH="data/processed/train_cleaned.csv",
        TEST_DATA_PATH="data/processed/test_cleaned.csv",
        MAX_FEATURES=1000,
        NGRAM_RANGE=[1, 2],  # fixed config
        MIN_DF=2,
        MAX_DF=0.90,
        RANDOM_SEED=42,
        PLOT_TFIDF=True,
        PLOT_WORDCLOUD=True,
        TFIDF_CONFIGS=[],  # disable sweep to enforce MAX_FEATURES=1000
    ),
    kernel_name="python3",
)
print("✓ Preprocessing completed")

# ============================================================================
# 3. Association Rules Mining (Apriori)
# ============================================================================
print("\n[3/6] 🔍 Running Association Rules Mining...")
pm.execute_notebook(
    "notebooks/03_mining_or_clustering.ipynb",
    "notebooks/runs/03_mining_or_clustering_run.ipynb",
    parameters=dict(
        TFIDF_DATA_PATH="data/processed/X_train_tfidf.npy",
        FEATURES_PATH="data/processed/feature_names.npy",
        MIN_SUPPORT=0.02,
        MIN_CONFIDENCE=0.4,
        MIN_LIFT=1.2,
        SUPPORT_RANGE=[0.02, 0.05, 0.08],
        CONFIDENCE_RANGE=[0.4, 0.6, 0.8],
        SWEEP_ASSOCIATION=True,
        N_CLUSTERS_KMEANS=5,
        K_RANGE=[2, 3, 4, 5, 6, 7, 8],
        SWEEP_K=True,
        MIN_CLUSTER_SIZE=50,
        RANDOM_SEED=42,
        PLOT_CLUSTERING=True,
        PLOT_ASSOCIATION_RULES=True,
    ),
    kernel_name="python3",
)
print("✓ Mining & Clustering completed")

# ============================================================================
# 4. Supervised Classification
# ============================================================================
print("\n[4/6] 🤖 Running Supervised Classification...")
pm.execute_notebook(
    "notebooks/04_modeling.ipynb",
    "notebooks/runs/04_modeling_run.ipynb",
    parameters=dict(
        X_TRAIN_PATH="data/processed/X_train_tfidf.npy",
        X_TEST_PATH="data/processed/X_test_tfidf.npy",
        Y_TRAIN_PATH="data/processed/y_train.npy",
        Y_TEST_PATH="data/processed/y_test.npy",
        TEST_SIZE=0.2,
        RANDOM_SEED=42,
        PLOT_CONFUSION_MATRIX=True,
        PLOT_LEARNING_CURVES=True,
        PLOT_ROC_CURVES=True,
        NB_ALPHAS=[0.1, 0.5, 1.0, 2.0],
        LR_C_VALUES=[0.01, 0.1, 1.0, 10.0],
        SVM_C_VALUES=[0.1, 1.0, 10.0],
        SWEEP_SAMPLE=20000,
    ),
    kernel_name="python3",
)
print("✓ Supervised Learning completed")

# ============================================================================
# 5. Semi-Supervised Learning
# ============================================================================
print("\n[5/6] 🧪 Running Semi-Supervised Learning...")
pm.execute_notebook(
    "notebooks/04b_semi_supervised.ipynb",
    "notebooks/runs/04b_semi_supervised_run.ipynb",
    parameters=dict(
        X_TRAIN_PATH="data/processed/X_train_tfidf.npy",
        Y_TRAIN_PATH="data/processed/y_train.npy",
        LABEL_PERCENTAGES=[0.1, 0.2, 0.5, 0.8],  # List is fine
        RANDOM_SEED=42,
        PLOT_PSEUDO_LABELS=True,
        PLOT_LEARNING_CURVES=True,
    ),
    kernel_name="python3",
)
print("✓ Semi-Supervised Learning completed")

# ============================================================================
# 6. Final Evaluation & Report
# ============================================================================
print("\n[6/6] 📈 Running Final Evaluation...")
pm.execute_notebook(
    "notebooks/05_evaluation_report.ipynb",
    "notebooks/runs/05_evaluation_report_run.ipynb",
    parameters=dict(
        RESULTS_DIR="outputs",
        MODELS_DIR="outputs/models",
        FIGURES_DIR="outputs/figures",
        PLOT_FINAL_REPORT=True,
    ),
    kernel_name="python3",
)
print("✓ Final Evaluation completed")

# ============================================================================ 
print("\n" + "="*70)
print("✅ PIPELINE COMPLETED SUCCESSFULLY")
print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*70)
print("\nOutput notebooks saved in: notebooks/runs/")
print("Results saved in: outputs/")

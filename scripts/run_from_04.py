"""
Resume pipeline from notebook 04 (NB01-03 already completed).
"""
import papermill as pm
import os
from datetime import datetime

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"Working directory: {os.getcwd()}")
os.makedirs("notebooks/runs", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)

print("="*70)
print("PIPELINE  (resuming from step 4)")
print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*70)

# ── 4. Supervised Classification ─────────────────────────────────────────────
print("\n[4/6] Running Supervised Classification...")
try:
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
        ),
        kernel_name="python3",
    )
    print("✓ Supervised Learning completed")
except Exception as e:
    print(f"✗ Supervised Learning FAILED: {e}")

# ── 5. Semi-Supervised Learning ───────────────────────────────────────────────
print("\n[5/6] Running Semi-Supervised Learning...")
try:
    pm.execute_notebook(
        "notebooks/04b_semi_supervised.ipynb",
        "notebooks/runs/04b_semi_supervised_run.ipynb",
        parameters=dict(
            X_TRAIN_PATH="data/processed/X_train_tfidf.npy",
            Y_TRAIN_PATH="data/processed/y_train.npy",
            LABEL_PERCENTAGES=[0.1, 0.2, 0.5, 0.8],
            RANDOM_SEED=42,
            PLOT_PSEUDO_LABELS=True,
            PLOT_LEARNING_CURVES=True,
        ),
        kernel_name="python3",
    )
    print("✓ Semi-Supervised Learning completed")
except Exception as e:
    print(f"✗ Semi-Supervised Learning FAILED: {e}")

# ── 6. Final Evaluation ───────────────────────────────────────────────────────
print("\n[6/6] Running Final Evaluation...")
try:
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
except Exception as e:
    print(f"✗ Final Evaluation FAILED: {e}")

print("\n" + "="*70)
print("PIPELINE RUN FINISHED")
print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*70)
print("\nOutput notebooks: notebooks/runs/")
print("Results:          outputs/")

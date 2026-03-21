"""
Resume pipeline from step 6: Final Evaluation Report (NB05).
Designed to run in tmux — output goes directly to terminal.
"""
import papermill as pm
import os
import sys
from datetime import datetime

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(f"Working directory: {os.getcwd()}")
os.makedirs("notebooks/runs", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)

print("="*70)
print("PIPELINE  (step 6/6 — Final Evaluation Report)")
print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*70)

print("\n[6/6] Running Final Evaluation Report...")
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
        log_output=True,        # stream cell output to terminal
        progress_bar=True,
    )
    print("\n✓ Final Evaluation completed")
except Exception as e:
    print(f"\n✗ Final Evaluation FAILED:\n{e}", file=sys.stderr)
    sys.exit(1)

print("\n" + "="*70)
print("PIPELINE COMPLETED")
print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*70)
print("\nOutput notebook : notebooks/runs/05_evaluation_report_run.ipynb")
print("Figures         : outputs/figures/")
print("Tables          : outputs/tables/")

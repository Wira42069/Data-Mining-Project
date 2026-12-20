"""
Run the whole KDD pipeline in order.

    python scripts/run_all.py                      # every stage (about 20-40 minutes with CHURN_N_JOBS=1)
    python scripts/run_all.py --from 4             # resume from stage 04
    python scripts/run_all.py --refreeze --fresh   # full clean re-run (resets the frozen criteria)

Stage 02 freezes the evaluation protocol; if they already exist it keeps them unless
--refreeze is passed. Stage 03 reuses cached results whose settings still
match; --fresh re-computes them.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
STAGES = [
    ("00", "00_download_data.py", "Get the dataset"),
    ("01", "01_explore_data.py", "Selection and data understanding"),
    ("02", "02_baseline_and_freeze.py", "60/20/20 split, baselines, freeze protocol"),
    ("03", "03_compare_models.py", "Tune and compare 11 model variants"),
    ("04", "04_select_and_test.py", "Select, calibrate on validation, test once"),
    ("05", "05_explain_model.py", "SHAP interpretation"),
    ("06", "06_sensitive_feature_check.py", "Gender / Senior Citizen sensitivity check"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the churn KDD pipeline.")
    parser.add_argument("--from", dest="start", type=int, default=0, help="first stage number to run")
    parser.add_argument("--refreeze", action="store_true", help="stage 02: overwrite the frozen protocol")
    parser.add_argument("--fresh", action="store_true", help="stage 03: ignore cached results")
    args = parser.parse_args()

    extra = {"02": ["--refreeze"] if args.refreeze else [],
             "03": ["--fresh"] if args.fresh else []}
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for number, script, title in STAGES:
        if int(number) < args.start:
            continue
        print(f"\n=== Stage {number}: {title} ===", flush=True)
        t0 = time.time()
        result = subprocess.run([sys.executable, str(SCRIPTS / script), *extra.get(number, [])], env=env)
        if result.returncode != 0:
            sys.exit(f"Stage {number} failed (exit code {result.returncode}). Fix it and rerun with --from {int(number)}")
        print(f"--- stage {number} finished in {time.time() - t0:.0f}s", flush=True)
    print("\nAll stages complete. Start the demo with:  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()

"""
Saving each run's results to disk.

Printing to the terminal is fine while you're watching it happen, but it's gone the moment you scroll past it or close the window. This module writes:
- the full report of each run (metrics, confusion matrix, fairness table, tuning) to a timestamped file in `results/`;
- one row per run to a single scoreboard CSV (`results/runs.csv`), so every run can be compared side by side.
"""
import json
import os
import platform

import joblib
import pandas as pd


def library_versions() -> dict:
    """The versions that matter for loading a saved model (W10 challenge B4)."""
    import numpy
    import sklearn
    import xgboost
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__, "pandas": pd.__version__, "numpy": numpy.__version__}


def versions_path(model_path: str) -> str:
    """models/model.joblib -> models/model_versions.json"""
    return os.path.splitext(model_path)[0] + "_versions.json"


def threshold_path(model_path: str) -> str:
    """models/model.joblib -> models/model_threshold.json"""
    return os.path.splitext(model_path)[0] + "_threshold.json"


def save_threshold(threshold: float, metric, model_path: str) -> None:
    """
    Saves the yes/no threshold next to the model (predict.py reads it).
    `metric` is the metric it was tuned on (None = not tuned: 0.5).
    """
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    with open(threshold_path(model_path), "w") as f:
        json.dump({"threshold": float(threshold), "metric": metric}, f, indent=2)


def save_model(pipeline, model_path: str) -> None:
    """Saves the fitted pipeline, and the library versions it was saved with next to it."""
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    joblib.dump(pipeline, model_path)
    with open(versions_path(model_path), "w") as f:
        json.dump(library_versions(), f, indent=2)


def save_run(results_dir: str, run: str, config: dict, report_text: str) -> str:
    """
    Writes one run's full report to `results_dir/run_<run>.txt`
    (the folder is created if needed) and returns the path.
    """
    os.makedirs(results_dir, exist_ok=True)

    path = os.path.join(results_dir, f"run_{run}.txt")
    cv_config = config["cv"]
    selection = config.get("feature_selection") or {}
    if selection.get("enabled", False):
        selection_line = (f"Feature selection: on  (VoteSelector, min_votes={selection.get('min_votes')}"
                          + (", min_votes tuned" if config.get("tuning", {}).get("enabled") else "")
                          + ")")
    else:
        selection_line = "Feature selection: off"

    header = (
        f"Run: {run}\n"
        f"Model: {config['model']['type']}  params={config['model'].get('params')}\n"
        f"{selection_line}\n"
        f"Numeric imputer: {config['preprocessing'].get('imputation', {}).get('numeric_strategy', 'median')}"
        + ("  (also sees the categorical columns)"
           if config['preprocessing'].get('imputation', {}).get('use_categorical') else "") + "\n"
        f"Test size: {config['test_set']['size']}  "
        f"random_state: {config['test_set']['random_state']}\n"
        f"Metrics: {', '.join(cv_config['metrics'])}\n"
        f"Selection metric: {cv_config['selection_metric']}\n"
        + "=" * 60 + "\n\n"
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(header + report_text)

    return path


def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Appends one run to the CSV at `path` (created if needed) and returns all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)

    return runs

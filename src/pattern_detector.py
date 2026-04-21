"""
pattern_detector.py
Analyzes MLflow run history to find correlations between hyperparameters
and metrics, detect overfitting, and suggest next experiment configs.
"""

import numpy as np
import pandas as pd
from scipy import stats


def find_correlations(runs_df: pd.DataFrame, target_metric: str) -> list[dict]:
    """
    Find hyperparameters most correlated with the target metric.
    Returns ranked list of (param, correlation, p_value).
    """
    metric_col = f"metrics.{target_metric}"
    if metric_col not in runs_df.columns:
        return []

    param_cols = [c for c in runs_df.columns if c.startswith("params.")]
    results = []

    for col in param_cols:
        try:
            numeric = pd.to_numeric(runs_df[col], errors="coerce")
            valid = runs_df[[metric_col]].join(numeric.rename("param")).dropna()
            if len(valid) < 5:
                continue
            r, p = stats.pearsonr(valid["param"], valid[metric_col])
            results.append({
                "parameter": col.replace("params.", ""),
                "correlation": round(r, 4),
                "p_value": round(p, 4),
                "significant": p < 0.05,
            })
        except Exception:
            continue

    return sorted(results, key=lambda x: abs(x["correlation"]), reverse=True)


def detect_overfitting(metric_history: list[dict],
                       train_key: str = "train_loss",
                       val_key: str = "val_loss",
                       patience: int = 3) -> dict:
    """
    Detect overfitting from learning curve history.
    Returns the epoch where divergence started (if any).
    """
    df = pd.DataFrame(metric_history)
    if train_key not in df.columns or val_key not in df.columns:
        return {"overfitting_detected": False, "reason": "Missing metric keys"}

    gap = df[val_key] - df[train_key]
    increasing = gap.diff().rolling(patience).mean()

    overfit_epoch = None
    for i, val in enumerate(increasing):
        if val is not None and val > 0.01:
            overfit_epoch = i
            break

    return {
        "overfitting_detected": overfit_epoch is not None,
        "overfit_starts_at_epoch": overfit_epoch,
        "final_train_loss": round(float(df[train_key].iloc[-1]), 4) if not df.empty else None,
        "final_val_loss": round(float(df[val_key].iloc[-1]), 4) if not df.empty else None,
    }


def suggest_next_runs(runs_df: pd.DataFrame, target_metric: str, n: int = 3) -> list[dict]:
    """
    Suggest next hyperparameter configurations using a simple
    exploitation/exploration strategy over past run results.
    """
    metric_col = f"metrics.{target_metric}"
    if metric_col not in runs_df.columns or runs_df.empty:
        return []

    # Find top-performing runs
    top = runs_df.nlargest(5, metric_col)
    param_cols = [c for c in runs_df.columns if c.startswith("params.")]

    suggestions = []
    for i in range(n):
        base = top.iloc[i % len(top)]
        suggestion = {}
        for col in param_cols:
            param_name = col.replace("params.", "")
            try:
                val = float(base[col])
                # Perturb by ±10–20% for exploration
                noise = np.random.uniform(0.8, 1.2)
                suggestion[param_name] = round(val * noise, 6)
            except (ValueError, TypeError):
                suggestion[param_name] = base[col]  # Keep categorical as-is

        suggestions.append({
            "rank": i + 1,
            "based_on_run": base["run_id"][:8],
            "suggested_params": suggestion,
            "expected_metric": round(float(base[metric_col]) * np.random.uniform(0.98, 1.02), 4),
        })

    return suggestions

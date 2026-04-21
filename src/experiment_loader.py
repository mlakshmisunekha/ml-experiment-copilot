"""
experiment_loader.py
Loads MLflow experiment runs into a structured pandas DataFrame
for analysis by the copilot agent.
"""

import logging
import os

import mlflow
import pandas as pd

logger = logging.getLogger(__name__)


class ExperimentLoader:
    def __init__(self, experiment_name: str):
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "mlruns")
        mlflow.set_tracking_uri(tracking_uri)

        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            raise ValueError(f"Experiment '{experiment_name}' not found at {tracking_uri}")

        self.experiment_id = experiment.experiment_id
        self.experiment_name = experiment_name
        self.runs_df = self._load_runs()
        logger.info("Loaded %d runs from experiment '%s'", len(self.runs_df), experiment_name)

    def _load_runs(self) -> pd.DataFrame:
        runs = mlflow.search_runs(
            experiment_ids=[self.experiment_id],
            order_by=["start_time DESC"],
            max_results=500,
        )
        return runs

    def get_summary(self) -> str:
        df = self.runs_df
        if df.empty:
            return "No runs found."

        metric_cols = [c for c in df.columns if c.startswith("metrics.")]
        param_cols = [c for c in df.columns if c.startswith("params.")]

        lines = [
            f"Total runs: {len(df)}",
            f"Status breakdown: {df['status'].value_counts().to_dict()}",
        ]

        if metric_cols:
            best = df[metric_cols].describe().loc[["min", "max", "mean"]].to_dict()
            lines.append(f"Metric ranges: {best}")

        lines.append(f"Hyperparameters tracked: {[c.replace('params.', '') for c in param_cols[:10]]}")
        return " | ".join(lines)

    def search_runs(self, metric: str = None, min_value: float = None,
                    max_value: float = None, status: str = None, limit: int = 10) -> list[dict]:
        df = self.runs_df.copy()
        if status:
            df = df[df["status"] == status.upper()]
        if metric and f"metrics.{metric}" in df.columns:
            col = f"metrics.{metric}"
            if min_value is not None:
                df = df[df[col] >= min_value]
            if max_value is not None:
                df = df[df[col] <= max_value]
            df = df.sort_values(col, ascending=False)
        return df.head(limit).to_dict(orient="records")

    def get_metric_history(self, run_id: str, metric: str) -> list[dict]:
        client = mlflow.tracking.MlflowClient()
        try:
            history = client.get_metric_history(run_id, metric)
            return [{"step": m.step, "value": m.value, "timestamp": m.timestamp} for m in history]
        except Exception as exc:
            return [{"error": str(exc)}]

    def compare_runs(self, run_id_a: str, run_id_b: str) -> dict:
        df = self.runs_df
        a = df[df["run_id"] == run_id_a].iloc[0].to_dict() if run_id_a in df["run_id"].values else {}
        b = df[df["run_id"] == run_id_b].iloc[0].to_dict() if run_id_b in df["run_id"].values else {}
        return {"run_a": a, "run_b": b}

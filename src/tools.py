"""tools.py — Tool definitions and dispatch for the ML Experiment Copilot agent."""

from pattern_detector import find_correlations, detect_overfitting, suggest_next_runs

TOOL_DEFINITIONS = [
    {
        "name": "search_runs",
        "description": "Search MLflow runs by metric range, status, or other filters.",
        "input_schema": {
            "type": "object",
            "properties": {
                "metric": {"type": "string", "description": "Metric name to filter by (e.g. 'val_loss')"},
                "min_value": {"type": "number"},
                "max_value": {"type": "number"},
                "status": {"type": "string", "enum": ["FINISHED", "FAILED", "RUNNING"]},
                "limit": {"type": "integer", "default": 10},
            },
        },
    },
    {
        "name": "compare_runs",
        "description": "Side-by-side comparison of two experiment runs — params, metrics, and tags.",
        "input_schema": {
            "type": "object",
            "properties": {
                "run_id_a": {"type": "string"},
                "run_id_b": {"type": "string"},
            },
            "required": ["run_id_a", "run_id_b"],
        },
    },
    {
        "name": "get_metric_history",
        "description": "Get epoch-level metric history for a run (learning curves).",
        "input_schema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "metric": {"type": "string"},
            },
            "required": ["run_id", "metric"],
        },
    },
    {
        "name": "detect_patterns",
        "description": "Analyze all runs to find which hyperparameters correlate most with a target metric.",
        "input_schema": {
            "type": "object",
            "properties": {
                "target_metric": {"type": "string", "description": "e.g. 'val_f1', 'test_accuracy'"},
            },
            "required": ["target_metric"],
        },
    },
    {
        "name": "suggest_next_run",
        "description": "Suggest the next N hyperparameter configurations to try, based on past results.",
        "input_schema": {
            "type": "object",
            "properties": {
                "target_metric": {"type": "string"},
                "n": {"type": "integer", "default": 3},
            },
            "required": ["target_metric"],
        },
    },
]


def execute_tool(name: str, args: dict, loader) -> dict:
    if name == "search_runs":
        return loader.search_runs(**args)
    elif name == "compare_runs":
        return loader.compare_runs(**args)
    elif name == "get_metric_history":
        return loader.get_metric_history(**args)
    elif name == "detect_patterns":
        return find_correlations(loader.runs_df, args["target_metric"])
    elif name == "suggest_next_run":
        return suggest_next_runs(loader.runs_df, args["target_metric"], args.get("n", 3))
    else:
        raise ValueError(f"Unknown tool: {name}")

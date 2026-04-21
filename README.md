# ml-experiment-copilot

A Claude-powered MLflow companion that analyzes your experiment history, spots hidden patterns in your runs, and suggests the next hyperparameter configuration to try — turning hundreds of experiment logs into actionable insights.

> Most ML teams have hundreds of MLflow runs sitting unused. This tool reads them all and tells you what they mean.

---

## What It Does

Ask it things like:

- *"Why do my validation losses plateau around epoch 8?"*
- *"Which hyperparameter combinations consistently overfit?"*
- *"What's the best configuration for F1 score on the test set?"*
- *"Suggest the next 3 runs I should try based on what's worked so far"*
- *"Compare experiment #42 vs #87 — what's different about their learning curves?"*

---

## Features

- **Experiment analyzer** — reads all MLflow runs, extracts params, metrics, and tags
- **Pattern detector** — identifies which hyperparameters correlate most with your target metric
- **Copilot chat** — Claude answers questions about your experiments with full run context
- **Next-run suggester** — recommends hyperparameter configs based on Bayesian reasoning over past runs
- **Run comparator** — side-by-side diff of any two experiment runs
- **Learning curve analyzer** — detects overfitting, underfitting, and instability patterns
- **Works with any MLflow backend** — local file store, Azure ML, Databricks

---

## Architecture

```
MLflow Tracking Server (local / Azure ML / Databricks)
        │  mlflow Python client
        ▼
Experiment Loader (all runs → structured DataFrame)
        │
        ▼
Copilot Agent (Claude + tools)
  ├── tool: search_runs        → filter by metric/param/tag
  ├── tool: compare_runs       → side-by-side diff
  ├── tool: get_metric_history → epoch-level learning curves
  ├── tool: suggest_next_run   → Bayesian-style recommendation
  └── tool: detect_patterns    → correlation analysis
        │
        ▼
CLI chat interface / FastAPI for IDE integration
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Agent | Anthropic Claude API (tool use) |
| Experiment Tracking | MLflow |
| Analysis | pandas, scipy, scikit-learn |
| Interface | Click CLI + FastAPI |

---

## Getting Started

```bash
git clone https://github.com/mlakshmisunekha/ml-experiment-copilot.git
cd ml-experiment-copilot
pip install -r requirements.txt
cp .env.example .env   # add ANTHROPIC_API_KEY + MLFLOW_TRACKING_URI

# Start the CLI copilot
python src/copilot.py --experiment-name "my_experiment"

# Or as an API
uvicorn src.api:app --reload
```

---

## Example Session

```
You: What's causing my model to overfit after epoch 6?

Copilot: Looking at your last 23 runs, I can see a consistent pattern:
runs with learning_rate > 0.005 and dropout < 0.3 all show val_loss
diverging from train_loss around epoch 6–8. The 4 runs without this
pattern all used dropout >= 0.4. I'd recommend trying run #24 with
lr=0.003, dropout=0.45 — that's the unexplored region most likely
to improve generalization.

You: Suggest the next 3 runs

Copilot: Based on your experiment history, here are the 3 most
informative configurations to try next: [...]
```

---

## Project Structure

```
ml-experiment-copilot/
├── src/
│   ├── copilot.py          # Main agent loop (Claude + tool use)
│   ├── tools.py            # Tool definitions + MLflow API calls
│   ├── experiment_loader.py # Load + structure MLflow runs
│   ├── pattern_detector.py  # Correlation + overfitting analysis
│   └── api.py              # FastAPI for IDE/notebook integration
├── tests/
│   └── test_pattern_detector.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## Environment Variables

```env
ANTHROPIC_API_KEY=
MLFLOW_TRACKING_URI=mlruns   # or https://your-mlflow-server
```

---

## Author

**Lakshmi Sunekha Matlaparthi** · [github.com/mlakshmisunekha](https://github.com/mlakshmisunekha)

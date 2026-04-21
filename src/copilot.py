"""
copilot.py
ML Experiment Copilot — Claude agent with MLflow tools.
Runs as an interactive CLI chat session.

Usage:
    python src/copilot.py --experiment-name "fraud_model"
"""

import argparse
import json
import logging
import os

import anthropic
from tools import TOOL_DEFINITIONS, execute_tool
from experiment_loader import ExperimentLoader

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
MAX_TURNS = 8

SYSTEM_PROMPT = """You are an expert ML experiment analyst with deep knowledge of:
- Hyperparameter optimization and Bayesian search strategies
- Diagnosing overfitting, underfitting, and training instability
- Reading MLflow experiment logs and learning curves
- Suggesting impactful next experiments based on past results

When answering, always:
1. Reference specific run IDs and metric values from the data
2. Explain the reasoning behind your suggestions
3. Be concise — data engineers and ML engineers prefer precision over verbosity
4. When suggesting next runs, provide concrete hyperparameter values

You have tools to search runs, compare experiments, fetch learning curves, and detect patterns."""


def run_agent(experiment_name: str, user_question: str, loader: ExperimentLoader) -> str:
    """Run one copilot turn and return the response."""
    context_summary = loader.get_summary()

    messages = [{
        "role": "user",
        "content": (
            f"Experiment: '{experiment_name}'\n"
            f"Summary: {context_summary}\n\n"
            f"Question: {user_question}"
        ),
    }]

    for _ in range(MAX_TURNS):
        response = _client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            tools=TOOL_DEFINITIONS,
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            return next((b.text for b in response.content if hasattr(b, "text")), "")

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    try:
                        result = execute_tool(block.name, block.input, loader)
                    except Exception as exc:
                        result = {"error": str(exc)}
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result, default=str),
                    })
            messages.append({"role": "user", "content": tool_results})

    return "Agent reached max turns without a final answer."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--tracking-uri", default=None)
    args = parser.parse_args()

    if args.tracking_uri:
        os.environ["MLFLOW_TRACKING_URI"] = args.tracking_uri

    loader = ExperimentLoader(args.experiment_name)
    n_runs = len(loader.runs_df)
    print(f"\n🔬 ML Experiment Copilot — '{args.experiment_name}' ({n_runs} runs loaded)")
    print("Type your question or 'exit' to quit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if question.lower() in ("exit", "quit", "q"):
            break
        if not question:
            continue

        print("\nCopilot: ", end="", flush=True)
        answer = run_agent(args.experiment_name, question, loader)
        print(answer)
        print()


if __name__ == "__main__":
    main()

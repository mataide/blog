"""
Agent Evaluation: MLflow make_judge for scoring agent tool usage.

Blog section: "Evaluation Shifts from Output Quality to Trajectory Quality"
Requirements: OPENAI_API_KEY (for registering and running the scorer)

Demonstrates how to define an LLM-as-judge scorer that evaluates
an agent's entire trace, not just its final output: did it pick
the right tools, avoid redundant calls, and use correct parameters?
"""

import os
import sys
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

if not os.environ.get("OPENAI_API_KEY"):
    print("OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
    sys.exit(1)

import mlflow
from mlflow.genai.judges import make_judge
from openai import OpenAI

tool_usage_scorer = make_judge(
    name="ToolUsageAppropriate",
    description="Judges whether appropriate tools were used",
    instructions="""
    You are evaluating tool usage by an AI agent.

    Given a trace: {{ trace }}

    Determine if:
    1. The agent selected the right tools for the task
    2. Tool calls were necessary (no redundant calls)
    3. Tool parameters were correct

    Return "yes" if tool usage was appropriate, "no" if not.
    """,
    feedback_value_type=Literal["yes", "no"],
)


# Simulate a multi-step agent: plan which tool to use, then answer.
# This creates a trace with multiple LLM calls that the scorer can evaluate.
mlflow.openai.autolog()


def agent_with_tools(inputs: dict) -> str:
    """Agent that plans tool usage then answers. Each step is traced."""
    client = OpenAI()
    planning = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a planning agent. Given the user's question, "
                    "decide which tool to use: 'search', 'calculator', or 'none'. "
                    "Reply with ONLY the tool name."
                ),
            },
            {"role": "user", "content": inputs["question"]},
        ],
    )
    tool_choice = planning.choices[0].message.content.strip()

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": f"You used the '{tool_choice}' tool. Answer concisely.",
            },
            {"role": "user", "content": inputs["question"]},
        ],
    )
    return response.choices[0].message.content


eval_data = [
    {"inputs": {"question": "What is 42 * 17?"}, "expected": "714"},
    {"inputs": {"question": "Who is the CEO of OpenAI?"}, "expected": "Sam Altman"},
]


if __name__ == "__main__":
    print("Running agent evaluation with tool usage scorer...\n")
    results = mlflow.genai.evaluate(
        data=eval_data,
        predict_fn=agent_with_tools,
        scorers=[tool_usage_scorer],
    )
    print("\nEvaluation Results:")
    print(results.tables[0])
    print("\nAlternatively, register the scorer for CLI use:")
    print("  mlflow traces evaluate --scorers ToolUsageAppropriate --trace-ids <id>")

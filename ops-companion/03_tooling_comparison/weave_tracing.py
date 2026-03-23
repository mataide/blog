"""
Tooling Comparison: W&B Weave tracing with @weave.op().

Blog section: "W&B Weave: The Experiment Tracker Evolved"
Requirements: OPENAI_API_KEY, WANDB_API_KEY (optional, uses anonymous mode if missing)

Demonstrates Weave's decorator-based tracing: inputs, outputs,
and latency captured automatically for any function.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

if not os.environ.get("OPENAI_API_KEY"):
    print("OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
    sys.exit(1)

if not os.environ.get("WANDB_API_KEY"):
    print("WANDB_API_KEY not set. Running in anonymous/offline mode.")
    os.environ["WANDB_MODE"] = "offline"

import weave
from openai import OpenAI

weave.init("technical-qa-project")

client = OpenAI()


@weave.op()
def technical_qa(question: str) -> str:
    """Traced QA function: inputs, outputs, and latency captured automatically."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer in two sentences or fewer."},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content


@weave.op()
def evaluate_response(question: str, response: str) -> dict:
    """Score response quality, also traced."""
    word_count = len(response.split())
    return {
        "concise": word_count <= 30,
        "word_count": word_count,
        "has_content": len(response.strip()) > 0,
    }


if __name__ == "__main__":
    print("Sending traced request via W&B Weave...")
    answer = technical_qa("What is the CAP theorem?")
    scores = evaluate_response("What is the CAP theorem?", answer)
    print(f"\nAnswer: {answer}")
    print(f"Scores: {scores}")
    print("\nDashboard at: https://wandb.ai (or check local wandb/ directory)")

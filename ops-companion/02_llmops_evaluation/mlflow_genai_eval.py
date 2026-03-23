"""
LLMOps Evaluation: MLflow 3 GenAI evaluation with custom LLM-as-judge scorers.

Blog section: "Evaluation Requires Judgment"
Requirements: OPENAI_API_KEY

Demonstrates how LLM evaluation differs from classical ML metrics:
instead of F1/accuracy, you use LLM judges to score faithfulness,
relevance, and guideline adherence.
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
from mlflow.genai.scorers import Guidelines
from mlflow.genai.judges import make_judge
from openai import OpenAI


relevance_scorer = make_judge(
    name="ResponseRelevance",
    description="Judges whether the response addresses the user's question",
    instructions="""
    Given the user's question in {{ inputs }} and the response in {{ outputs }},
    determine if the response directly and fully addresses the question.
    Return "yes" if relevant and complete, "no" if off-topic or incomplete.
    """,
    feedback_value_type=Literal["yes", "no"],
)


def my_qa_app(inputs: dict) -> str:
    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer concisely based on facts."},
            {"role": "user", "content": inputs["question"]},
        ],
    )
    return response.choices[0].message.content


eval_data = [
    {"inputs": {"question": "What is the capital of France?"}, "expected": "Paris"},
    {"inputs": {"question": "Who wrote Hamlet?"}, "expected": "William Shakespeare"},
    {
        "inputs": {"question": "What is the boiling point of water?"},
        "expected": "100 C",
    },
]


if __name__ == "__main__":
    print("Running MLflow GenAI evaluation...")
    results = mlflow.genai.evaluate(
        data=eval_data,
        predict_fn=my_qa_app,
        scorers=[
            relevance_scorer,
            Guidelines(
                name="conciseness", guidelines="Response should be under 50 words"
            ),
        ],
    )
    print("\nEvaluation Results:")
    print(results.tables[0])

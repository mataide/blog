"""
LLMOps Evaluation: LangSmith tracing and evaluation with custom evaluators.

Blog section: "Evaluation Requires Judgment"
Requirements: OPENAI_API_KEY, LANGSMITH_API_KEY

Demonstrates LangSmith's evaluation mental model: datasets, @traceable
functions, and custom evaluator functions that receive (run, example) pairs.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

if not os.environ.get("OPENAI_API_KEY"):
    print("OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
    sys.exit(1)

if not os.environ.get("LANGSMITH_API_KEY"):
    print("LANGSMITH_API_KEY not set. Skipping LangSmith example.")
    print("Get a free key at https://smith.langchain.com (5K traces/month free).")
    sys.exit(0)

os.environ["LANGSMITH_TRACING"] = "true"

from langsmith import Client, traceable
from langsmith.evaluation import evaluate
from openai import OpenAI

client = Client()

DATASET_NAME = "qa_eval_dataset"

# Sample QA pairs used to create the dataset if it doesn't exist yet.
QA_EXAMPLES = [
    {"inputs": {"question": "What is the capital of France?"}, "outputs": {"answer": "Paris"}},
    {"inputs": {"question": "Who wrote Hamlet?"}, "outputs": {"answer": "William Shakespeare"}},
    {"inputs": {"question": "What is the boiling point of water?"}, "outputs": {"answer": "100 C"}},
]


def get_or_create_dataset() -> str:
    """Return the dataset name, creating it with sample data if it doesn't exist."""
    existing = [ds for ds in client.list_datasets() if ds.name == DATASET_NAME]
    if existing:
        print(f"  Using existing dataset '{DATASET_NAME}'")
        return DATASET_NAME

    print(f"  Creating dataset '{DATASET_NAME}' with {len(QA_EXAMPLES)} examples...")
    dataset = client.create_dataset(DATASET_NAME, description="QA evaluation dataset for blog companion code")
    client.create_examples(
        inputs=[ex["inputs"] for ex in QA_EXAMPLES],
        outputs=[ex["outputs"] for ex in QA_EXAMPLES],
        dataset_id=dataset.id,
    )
    return DATASET_NAME


@traceable(name="qa_system", run_type="chain")
def qa_system(inputs: dict) -> dict:
    """Production QA system wrapped for tracing."""
    llm = OpenAI()
    response = llm.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": inputs["question"]}],
    )
    return {"answer": response.choices[0].message.content}


def faithfulness_evaluator(run, example):
    prediction = run.outputs.get("answer", "")
    reference = example.outputs.get("answer", "")
    # Simple substring check. In production, use an LLM judge here
    # for real faithfulness evaluation (e.g., DeepEval or RAGAS).
    score = 1.0 if reference.lower() in prediction.lower() else 0.0
    return {"key": "faithfulness", "score": score}


def conciseness_evaluator(run, example):
    answer = run.outputs.get("answer", "")
    word_count = len(answer.split())
    return {"key": "conciseness", "score": 1.0 if word_count < 50 else 0.0}


if __name__ == "__main__":
    print("Running LangSmith evaluation...\n")
    dataset_name = get_or_create_dataset()

    results = evaluate(
        qa_system,
        data=dataset_name,
        evaluators=[faithfulness_evaluator, conciseness_evaluator],
        experiment_prefix="qa_v2",
        metadata={"model": "gpt-4o-mini", "version": "2.0"},
    )
    print(f"\nExperiment: {results.experiment_name}")
    for row in results.results:
        print(f"  Example {row['example'].id}: {row['evaluation_results']}")

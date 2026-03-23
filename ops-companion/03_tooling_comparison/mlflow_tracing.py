"""
Tooling Comparison: MLflow 3 auto-tracing for OpenAI.

Blog section: "MLflow 3: The Open-Source Generalist"
Requirements: OPENAI_API_KEY

One-line setup: mlflow.openai.autolog() traces every OpenAI call
with zero code changes. View traces at http://localhost:5000.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

if not os.environ.get("OPENAI_API_KEY"):
    print("OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
    sys.exit(1)

import mlflow
from openai import OpenAI

mlflow.openai.autolog()

client = OpenAI()


if __name__ == "__main__":
    print("Sending traced request via MLflow autolog...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a concise technical writer."},
            {"role": "user", "content": "Explain the CAP theorem in two sentences."},
        ],
    )
    print(f"\nResponse: {response.choices[0].message.content}")
    print("\nTrace visible at: http://localhost:5000 (run: mlflow ui --port 5000)")

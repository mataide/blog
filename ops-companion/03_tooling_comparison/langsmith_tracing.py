"""
Tooling Comparison: LangSmith tracing with @traceable and wrap_openai.

Blog section: "LangSmith: The Tracing-First Specialist"
Requirements: OPENAI_API_KEY, LANGSMITH_API_KEY

Demonstrates nested tracing: a multi-step QA pipeline where each
OpenAI call appears as a child span in the trace tree.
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

from langsmith import traceable
from langsmith.wrappers import wrap_openai
from openai import OpenAI

client = wrap_openai(OpenAI())


@traceable(name="technical_qa", run_type="chain", tags=["production", "v2"])
def technical_qa(question: str) -> str:
    """Multi-step QA with nested tracing."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": question}],
    )
    draft = response.choices[0].message.content

    refined = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": draft},
            {"role": "user", "content": "Make it more concise. Max 2 sentences."},
        ],
    )
    return refined.choices[0].message.content


if __name__ == "__main__":
    print("Sending traced request via LangSmith...")
    result = technical_qa("What is the CAP theorem?")
    print(f"\nResponse: {result}")
    print("\nFull trace tree visible at: https://smith.langchain.com")

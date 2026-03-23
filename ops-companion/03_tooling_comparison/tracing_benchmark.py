"""
Performance: Tracing overhead benchmark across platforms.

Blog section: "Edge Cases and Pitfalls > Pitfall 2" + "Performance Considerations"
Requirements: OPENAI_API_KEY

Measures the latency overhead of MLflow auto-tracing on OpenAI calls.
Extend this to benchmark LangSmith and Weave by uncommenting sections.
"""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

if not os.environ.get("OPENAI_API_KEY"):
    print("OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
    sys.exit(1)

import mlflow
from openai import OpenAI

client = OpenAI()

N_CALLS = 20  # Reduce for faster runs; increase for more accurate measurements


def benchmark_with_tracing(n_calls: int = N_CALLS) -> float:
    start = time.perf_counter()
    for _ in range(n_calls):
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Say 'hello'"}],
            max_tokens=5,
        )
    return (time.perf_counter() - start) / n_calls


def benchmark_without_tracing(n_calls: int = N_CALLS) -> float:
    start = time.perf_counter()
    for _ in range(n_calls):
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Say 'hello'"}],
            max_tokens=5,
        )
    return (time.perf_counter() - start) / n_calls


if __name__ == "__main__":
    print(f"Benchmarking tracing overhead ({N_CALLS} calls each)...\n")

    # Configure tracing state BEFORE the timed loops so setup cost
    # isn't included in the measurement.
    mlflow.openai.autolog(disable=True)
    avg_without = benchmark_without_tracing()

    mlflow.openai.autolog()
    avg_with = benchmark_with_tracing()
    overhead_ms = (avg_with - avg_without) * 1000
    overhead_pct = (avg_with - avg_without) / avg_without * 100

    print(f"  Without tracing: {avg_without*1000:.1f}ms avg")
    print(f"  With MLflow autolog: {avg_with*1000:.1f}ms avg")
    print(f"  Overhead: +{overhead_ms:.1f}ms (+{overhead_pct:.1f}%)")
    print(f"\n  At 1000 req/s, that's {overhead_ms:.0f}s of cumulative latency per second.")
    print("\n  Fix: use sampling. Trace 1-10% of production traffic, not 100%.")

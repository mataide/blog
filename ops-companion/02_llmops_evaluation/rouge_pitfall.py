"""
Pitfall: Why ROUGE scores are misleading for LLM evaluation.

Blog section: "Edge Cases and Pitfalls > Pitfall 1"
Requirements: No API keys needed.

Demonstrates that ROUGE measures n-gram overlap, not factual correctness.
A hallucinated response using similar words scores equally well.
"""

from rouge_score import rouge_scorer


def demonstrate_rouge_pitfall():
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    # Correct response
    correct = scorer.score(
        "The capital of France is Paris, a city known for the Eiffel Tower.",
        "Paris is the capital of France.",
    )

    # Hallucinated response using similar vocabulary
    hallucinated = scorer.score(
        "The capital of France is Lyon, a city known for the Eiffel Tower.",
        "Paris is the capital of France.",
    )

    print("ROUGE-L Scores (higher = more n-gram overlap):\n")
    print(f"  Correct response:      {correct['rougeL'].fmeasure:.3f}")
    print(f"  Hallucinated response: {hallucinated['rougeL'].fmeasure:.3f}")
    print(f"\n  Difference:            {correct['rougeL'].fmeasure - hallucinated['rougeL'].fmeasure:.3f}")
    print("\nThe hallucinated response scores nearly as well as the correct one.")
    print("ROUGE measures word overlap, not factual correctness.")
    print("\nUse faithfulness metrics (DeepEval, RAGAS) or LLM-as-judge instead.")


if __name__ == "__main__":
    demonstrate_rouge_pitfall()

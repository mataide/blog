"""
AgentOps Safety: False-positive-resistant loop detection using action signatures.

Blog section: "Edge Cases and Pitfalls > Pitfall 4"
Requirements: No API keys needed.

The embedding-based loop detector from budget_gate.py triggers false
positives when an agent legitimately processes similar items (e.g.,
summarizing 50 similar documents). This module shows the fix: track
(action_type, target_id) pairs instead of message content similarity.
"""

from dataclasses import dataclass
from time import time
from collections import Counter


@dataclass
class ActionSignature:
    action_type: str  # "summarize", "search", "api_call"
    target_id: str  # Document ID, API endpoint, etc.
    timestamp: float


class ActionBasedLoopDetector:
    """Detect loops by repeated (action_type, target_id) pairs."""

    def __init__(self, max_repeats: int = 3, window_size: int = 20):
        self.max_repeats = max_repeats
        self.window_size = window_size
        self.history: list[ActionSignature] = []

    def check(self, action_type: str, target_id: str) -> bool:
        """Returns True if safe, raises if loop detected."""
        sig = ActionSignature(action_type, target_id, time())
        self.history.append(sig)

        # Only look at recent window
        recent = self.history[-self.window_size :]
        pair_counts = Counter(
            (a.action_type, a.target_id) for a in recent
        )

        repeated = pair_counts.get((action_type, target_id), 0)
        if repeated > self.max_repeats:
            raise LoopDetectedError(
                f"Action ({action_type}, {target_id}) repeated {repeated} times "
                f"in last {self.window_size} actions (limit: {self.max_repeats})"
            )
        return True


class LoopDetectedError(Exception):
    pass


if __name__ == "__main__":
    detector = ActionBasedLoopDetector(max_repeats=2, window_size=10)

    print("Action-Based Loop Detection Demo\n")

    # Legitimate: summarizing different documents (no false positive)
    docs = ["doc-001", "doc-002", "doc-003", "doc-004", "doc-005"]
    for doc_id in docs:
        detector.check("summarize", doc_id)
        print(f"  summarize({doc_id}): OK")

    print()

    # Actual loop: same action on same target
    detector2 = ActionBasedLoopDetector(max_repeats=2, window_size=10)
    for i in range(3):
        try:
            detector2.check("search", "weather-api")
            print(f"  search(weather-api) attempt {i+1}: OK")
        except LoopDetectedError as e:
            print(f"  search(weather-api) attempt {i+1}: BLOCKED - {e}")

    print("\nAction-based detection avoids false positives on similar content.")

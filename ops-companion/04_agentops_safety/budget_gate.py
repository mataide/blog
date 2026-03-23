"""
AgentOps Safety: Budget gate with rate limiting and loop detection.

Blog section: "Safety Is an Operational Concern, Not Just a Policy"
Requirements: No API keys needed.

Implements pre-flight checks that run before every agent action:
- Budget ceiling enforcement
- Per-minute rate limiting
- Loop detection via embedding similarity
"""

from dataclasses import dataclass, field
from time import time

import numpy as np


class BudgetExceededError(Exception):
    pass


class RateLimitError(Exception):
    pass


class LoopDetectedError(Exception):
    pass


@dataclass
class AgentBudgetGate:
    """Pre-flight check before every agent action."""

    max_budget_usd: float = 50.0
    max_calls_per_minute: int = 30
    loop_similarity_threshold: float = 0.95
    spent_usd: float = 0.0
    call_timestamps: list = field(default_factory=list)
    recent_embeddings: list = field(default_factory=list)

    def pre_flight_check(self, estimated_cost: float, msg_embedding=None) -> bool:
        # Budget gate
        if self.spent_usd + estimated_cost > self.max_budget_usd:
            raise BudgetExceededError(
                f"Would exceed budget: ${self.spent_usd:.2f} + ${estimated_cost:.2f} "
                f"> ${self.max_budget_usd:.2f}"
            )

        # Rate limiting
        now = time()
        self.call_timestamps = [t for t in self.call_timestamps if now - t < 60]
        if len(self.call_timestamps) >= self.max_calls_per_minute:
            raise RateLimitError(
                f"{len(self.call_timestamps)} calls in last 60s "
                f"(limit: {self.max_calls_per_minute})"
            )

        # Loop detection via embedding similarity
        if msg_embedding is not None:
            if self.recent_embeddings:
                similarities = [
                    np.dot(msg_embedding, prev)
                    / (np.linalg.norm(msg_embedding) * np.linalg.norm(prev))
                    for prev in self.recent_embeddings[-10:]
                ]
                if max(similarities) > self.loop_similarity_threshold:
                    raise LoopDetectedError(
                        f"Message similarity {max(similarities):.3f} exceeds "
                        f"threshold {self.loop_similarity_threshold}"
                    )
            self.recent_embeddings.append(msg_embedding)

        self.call_timestamps.append(now)
        self.spent_usd += estimated_cost
        return True


if __name__ == "__main__":
    gate = AgentBudgetGate(max_budget_usd=1.0, max_calls_per_minute=5)

    print("AgentBudgetGate Demo\n")

    # Normal calls
    for i in range(3):
        gate.pre_flight_check(0.10)
        print(f"  Call {i+1}: OK (spent ${gate.spent_usd:.2f})")

    # Budget exceeded
    try:
        gate.pre_flight_check(0.80)
    except BudgetExceededError as e:
        print(f"  Call 4: BLOCKED - {e}")

    # Loop detection
    gate2 = AgentBudgetGate(max_budget_usd=100.0, loop_similarity_threshold=0.95)
    embedding_a = np.array([1.0, 0.0, 0.0])
    embedding_b = np.array([0.999, 0.01, 0.0])  # Very similar to a

    gate2.pre_flight_check(0.01, msg_embedding=embedding_a)
    print(f"\n  Embedding A: OK")
    try:
        gate2.pre_flight_check(0.01, msg_embedding=embedding_b)
    except LoopDetectedError as e:
        print(f"  Embedding B (similar): BLOCKED - {e}")

    print("\nAll safety checks working.")

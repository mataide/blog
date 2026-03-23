"""
Tests for AgentBudgetGate and ActionBasedLoopDetector.

Requirements: No API keys needed. Run with: pytest test_budget_gate.py -v
"""

import numpy as np
import pytest
from time import time

from budget_gate import AgentBudgetGate, BudgetExceededError, RateLimitError, LoopDetectedError
from action_signature import ActionBasedLoopDetector
from action_signature import LoopDetectedError as ActionLoopDetectedError


class TestBudgetGate:
    def test_allows_within_budget(self):
        gate = AgentBudgetGate(max_budget_usd=10.0)
        assert gate.pre_flight_check(5.0) is True
        assert gate.spent_usd == 5.0

    def test_blocks_over_budget(self):
        gate = AgentBudgetGate(max_budget_usd=1.0)
        gate.pre_flight_check(0.50)
        with pytest.raises(BudgetExceededError):
            gate.pre_flight_check(0.60)

    def test_tracks_cumulative_spend(self):
        gate = AgentBudgetGate(max_budget_usd=10.0)
        gate.pre_flight_check(3.0)
        gate.pre_flight_check(4.0)
        assert gate.spent_usd == 7.0

    def test_rate_limit_blocks_burst(self):
        gate = AgentBudgetGate(max_budget_usd=1000.0, max_calls_per_minute=3)
        gate.pre_flight_check(0.01)
        gate.pre_flight_check(0.01)
        gate.pre_flight_check(0.01)
        with pytest.raises(RateLimitError):
            gate.pre_flight_check(0.01)

    def test_loop_detection_blocks_similar_embeddings(self):
        gate = AgentBudgetGate(
            max_budget_usd=100.0,
            loop_similarity_threshold=0.95,
        )
        emb_a = np.array([1.0, 0.0, 0.0])
        emb_b = np.array([0.9999, 0.001, 0.0])  # cosine sim > 0.95

        gate.pre_flight_check(0.01, msg_embedding=emb_a)
        with pytest.raises(LoopDetectedError):
            gate.pre_flight_check(0.01, msg_embedding=emb_b)

    def test_loop_detection_allows_different_embeddings(self):
        gate = AgentBudgetGate(
            max_budget_usd=100.0,
            loop_similarity_threshold=0.95,
        )
        emb_a = np.array([1.0, 0.0, 0.0])
        emb_b = np.array([0.0, 1.0, 0.0])  # orthogonal, cosine sim = 0

        gate.pre_flight_check(0.01, msg_embedding=emb_a)
        assert gate.pre_flight_check(0.01, msg_embedding=emb_b) is True

    def test_no_embedding_skips_loop_check(self):
        gate = AgentBudgetGate(max_budget_usd=100.0)
        assert gate.pre_flight_check(0.01) is True
        assert gate.pre_flight_check(0.01) is True


class TestActionBasedLoopDetector:
    def test_allows_different_targets(self):
        detector = ActionBasedLoopDetector(max_repeats=2)
        for i in range(10):
            assert detector.check("summarize", f"doc-{i}") is True

    def test_blocks_repeated_same_target(self):
        detector = ActionBasedLoopDetector(max_repeats=2)
        detector.check("search", "api-endpoint")
        detector.check("search", "api-endpoint")
        with pytest.raises(ActionLoopDetectedError):
            detector.check("search", "api-endpoint")

    def test_different_action_types_dont_conflict(self):
        detector = ActionBasedLoopDetector(max_repeats=2)
        detector.check("search", "target-1")
        detector.check("search", "target-1")
        # Same target but different action type is fine
        assert detector.check("summarize", "target-1") is True

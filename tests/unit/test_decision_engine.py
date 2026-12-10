"""
Unit Tests — Decision Engine
===============================
Tests for src/deployment/decision_engine.py

Validates all four decision tiers are reachable, escalation logic,
risk level assignments, and edge cases.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.deployment.decision_engine import DecisionEngine, Decision, RiskLevel


class TestDecisionEngine:
    """Tests for the DecisionEngine."""

    @pytest.fixture
    def engine(self):
        """Create a DecisionEngine with default thresholds."""
        return DecisionEngine(
            block_threshold=0.7,
            flag_threshold=0.3,
            confidence_threshold=0.6,
            auto_block_threshold=0.9,
        )

    # ── Tier reachability tests ────────────────────────────────────────

    def test_allow_decision(self, engine):
        """Low spoof probability + high confidence → ALLOW."""
        decision = engine.decide(spoof_probability=0.1, confidence=0.9)
        assert decision.action == "allow"
        assert decision.risk_level == RiskLevel.LOW

    def test_flag_for_review_moderate_spoof(self, engine):
        """Moderate spoof probability + high confidence → FLAG."""
        decision = engine.decide(spoof_probability=0.5, confidence=0.8)
        assert decision.action == "flag_for_review"
        assert decision.risk_level == RiskLevel.MEDIUM

    def test_block_high_spoof(self, engine):
        """High spoof probability + high confidence → BLOCK."""
        decision = engine.decide(spoof_probability=0.75, confidence=0.8)
        assert decision.action == "block"
        assert decision.risk_level == RiskLevel.HIGH

    def test_auto_block_very_high_spoof(self, engine):
        """Very high spoof probability + high confidence → AUTO-BLOCK (CRITICAL)."""
        decision = engine.decide(spoof_probability=0.95, confidence=0.9)
        assert decision.action == "block"
        assert decision.risk_level == RiskLevel.CRITICAL

    def test_low_confidence_always_flags(self, engine):
        """Low confidence should always flag for review, regardless of spoof probability."""
        # Low prob + low confidence
        d1 = engine.decide(spoof_probability=0.1, confidence=0.3)
        assert d1.action == "flag_for_review"

        # High prob + low confidence
        d2 = engine.decide(spoof_probability=0.9, confidence=0.3)
        assert d2.action == "flag_for_review"

    # ── Escalation tests ──────────────────────────────────────────────

    def test_block_triggers_escalation(self, engine):
        """BLOCK (HIGH risk) should trigger escalation."""
        decision = engine.decide(spoof_probability=0.75, confidence=0.8)
        assert decision.should_escalate is True

    def test_auto_block_no_escalation(self, engine):
        """AUTO-BLOCK (CRITICAL) should NOT escalate — automatic action."""
        decision = engine.decide(spoof_probability=0.95, confidence=0.9)
        assert decision.should_escalate is False

    def test_allow_no_escalation(self, engine):
        """ALLOW should NOT escalate."""
        decision = engine.decide(spoof_probability=0.1, confidence=0.9)
        assert decision.should_escalate is False

    def test_flag_triggers_escalation(self, engine):
        """FLAG should trigger escalation (needs human review)."""
        decision = engine.decide(spoof_probability=0.5, confidence=0.8)
        assert decision.should_escalate is True

    # ── Decision output validation ────────────────────────────────────

    def test_decision_has_explanation(self, engine):
        """Every decision should have a non-empty explanation."""
        decision = engine.decide(spoof_probability=0.5, confidence=0.8)
        assert isinstance(decision.explanation, str)
        assert len(decision.explanation) > 0

    def test_decision_preserves_probability(self, engine):
        """Decision should preserve the input spoof probability."""
        decision = engine.decide(spoof_probability=0.42, confidence=0.85)
        assert decision.spoof_probability == 0.42

    def test_decision_preserves_confidence(self, engine):
        """Decision should preserve the input confidence score."""
        decision = engine.decide(spoof_probability=0.3, confidence=0.77)
        assert decision.confidence == 0.77

    def test_codec_info_from_probs(self, engine):
        """Codec probs should be decoded into codec_info dict."""
        codec_probs = np.array([0.1, 0.1, 0.6, 0.1, 0.1])  # AMR-NB dominant
        decision = engine.decide(
            spoof_probability=0.5,
            confidence=0.8,
            codec_probs=codec_probs,
        )
        assert "detected_codec" in decision.codec_info
        assert decision.codec_info["detected_codec"] == "amr_nb"

    def test_no_codec_probs_empty_info(self, engine):
        """Without codec probs, codec_info should be empty."""
        decision = engine.decide(spoof_probability=0.5, confidence=0.8)
        assert decision.codec_info == {}

    # ── Boundary tests ────────────────────────────────────────────────

    def test_exact_block_threshold(self, engine):
        """Spoof probability exactly at block_threshold should block."""
        decision = engine.decide(spoof_probability=0.7, confidence=0.8)
        assert decision.action == "block"

    def test_exact_flag_threshold(self, engine):
        """Spoof probability exactly at flag_threshold should flag."""
        decision = engine.decide(spoof_probability=0.3, confidence=0.8)
        assert decision.action == "flag_for_review"

    def test_just_below_flag_threshold(self, engine):
        """Spoof probability just below flag_threshold should allow."""
        decision = engine.decide(spoof_probability=0.29, confidence=0.8)
        assert decision.action == "allow"

    # ── Risk level enum ───────────────────────────────────────────────

    def test_risk_level_values(self):
        """RiskLevel enum should have correct string values."""
        assert RiskLevel.LOW.value == "low"
        assert RiskLevel.MEDIUM.value == "medium"
        assert RiskLevel.HIGH.value == "high"
        assert RiskLevel.CRITICAL.value == "critical"

    # ── Custom thresholds ─────────────────────────────────────────────

    def test_custom_thresholds(self):
        """Engine should respect custom threshold configuration."""
        engine = DecisionEngine(
            block_threshold=0.5,
            flag_threshold=0.2,
            confidence_threshold=0.4,
            auto_block_threshold=0.8,
        )
        # 0.6 > 0.5 block threshold → should block
        decision = engine.decide(spoof_probability=0.6, confidence=0.7)
        assert decision.action == "block"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

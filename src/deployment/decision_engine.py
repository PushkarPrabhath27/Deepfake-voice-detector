"""
Decision Engine — Production Decision Logic
==============================================
Translates model outputs into actionable call-center decisions with
configurable risk thresholds.

Author: Pushkal
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Risk level classification for detected calls."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Decision:
    """Production decision output.

    Attributes:
        action: Recommended action (e.g., 'allow', 'flag', 'block').
        risk_level: Risk classification.
        spoof_probability: Raw spoof probability.
        confidence: Model confidence score.
        explanation: Human-readable explanation.
        should_escalate: Whether to escalate to human reviewer.
        codec_info: Detected codec and related information.
    """
    action: str
    risk_level: RiskLevel
    spoof_probability: float
    confidence: float
    explanation: str
    should_escalate: bool
    codec_info: Dict[str, str]


class DecisionEngine:
    """Configurable decision engine for production deployment.

    Uses a two-dimensional decision matrix based on:
    1. Spoof probability
    2. Model confidence (uncertainty-derived)

    Decision matrix:
        High confidence + Low spoof prob  → ALLOW
        High confidence + High spoof prob → BLOCK
        Low confidence  + Any prob        → FLAG for manual review

    Args:
        block_threshold: Probability above which to block. Default 0.7.
        flag_threshold: Probability above which to flag. Default 0.3.
        confidence_threshold: Below this, always flag for review. Default 0.6.
        auto_block_threshold: Above this prob + high confidence, auto-block. Default 0.9.
    """

    def __init__(
        self,
        block_threshold: float = 0.7,
        flag_threshold: float = 0.3,
        confidence_threshold: float = 0.6,
        auto_block_threshold: float = 0.9,
    ):
        self.block_threshold = block_threshold
        self.flag_threshold = flag_threshold
        self.confidence_threshold = confidence_threshold
        self.auto_block_threshold = auto_block_threshold

    def decide(
        self,
        spoof_probability: float,
        confidence: float,
        codec_probs: Optional[np.ndarray] = None,
        branch_weights: Optional[Dict[str, float]] = None,
    ) -> Decision:
        """Make a production decision.

        Args:
            spoof_probability: Fused spoof probability from model.
            confidence: Confidence score (1 - uncertainty).
            codec_probs: Soft codec probabilities.
            branch_weights: Branch importance weights.

        Returns:
            Decision with action, risk level, and explanation.
        """
        codec_names = ["g711_ulaw", "g711_alaw", "amr_nb", "opus", "gsm"]
        codec_info = {}
        if codec_probs is not None:
            detected_idx = int(np.argmax(codec_probs))
            codec_info = {
                "detected_codec": codec_names[detected_idx],
                "codec_confidence": f"{float(codec_probs[detected_idx]):.2%}",
            }

        # ── Decision logic ───────────────────────────────────────────────
        # Low confidence → always flag for manual review
        if confidence < self.confidence_threshold:
            return Decision(
                action="flag_for_review",
                risk_level=RiskLevel.MEDIUM,
                spoof_probability=spoof_probability,
                confidence=confidence,
                explanation=(
                    f"Model uncertainty is high (confidence={confidence:.2%}). "
                    f"Spoof probability={spoof_probability:.2%}. "
                    "Flagged for human review due to insufficient certainty."
                ),
                should_escalate=True,
                codec_info=codec_info,
            )

        # High confidence + very high spoof → auto-block
        if spoof_probability >= self.auto_block_threshold:
            return Decision(
                action="block",
                risk_level=RiskLevel.CRITICAL,
                spoof_probability=spoof_probability,
                confidence=confidence,
                explanation=(
                    f"High-confidence deepfake detection. "
                    f"Spoof probability={spoof_probability:.2%}, "
                    f"confidence={confidence:.2%}. Auto-blocked."
                ),
                should_escalate=False,
                codec_info=codec_info,
            )

        # High confidence + above block threshold → block
        if spoof_probability >= self.block_threshold:
            return Decision(
                action="block",
                risk_level=RiskLevel.HIGH,
                spoof_probability=spoof_probability,
                confidence=confidence,
                explanation=(
                    f"Deepfake likely detected. "
                    f"Spoof probability={spoof_probability:.2%}, "
                    f"confidence={confidence:.2%}."
                ),
                should_escalate=True,
                codec_info=codec_info,
            )

        # Above flag threshold → flag
        if spoof_probability >= self.flag_threshold:
            return Decision(
                action="flag_for_review",
                risk_level=RiskLevel.MEDIUM,
                spoof_probability=spoof_probability,
                confidence=confidence,
                explanation=(
                    f"Moderate spoof indicators detected. "
                    f"Spoof probability={spoof_probability:.2%}. "
                    "Flagged for supervisor review."
                ),
                should_escalate=True,
                codec_info=codec_info,
            )

        # Low spoof probability → allow
        return Decision(
            action="allow",
            risk_level=RiskLevel.LOW,
            spoof_probability=spoof_probability,
            confidence=confidence,
            explanation=(
                f"Call appears genuine. "
                f"Spoof probability={spoof_probability:.2%}, "
                f"confidence={confidence:.2%}."
            ),
            should_escalate=False,
            codec_info=codec_info,
        )

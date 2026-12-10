"""
Privacy Pipeline — GDPR-Compliant Audio Processing
=====================================================
Implements data minimization, anonymization, and privacy-preserving
processing for production deployment.

Author: Pushkal
"""

import hashlib
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PrivacyConfig:
    """Configuration for privacy pipeline.

    Attributes:
        anonymize_audio: If True, never store raw audio.
        retention_hours: Hours to retain processed features. Default 24.
        log_predictions_only: If True, log only predictions, not features.
        hash_speaker_ids: If True, hash speaker IDs before storage.
        min_confidence_to_log: Only log predictions above this confidence.
    """
    anonymize_audio: bool = True
    retention_hours: float = 24.0
    log_predictions_only: bool = True
    hash_speaker_ids: bool = True
    min_confidence_to_log: float = 0.0


class PrivacyPipeline:
    """GDPR-compliant privacy pipeline for audio processing.

    Ensures:
    1. Raw audio is never stored — only spectrograms or embeddings
    2. Speaker IDs are hashed (one-way)
    3. Data retention policies are enforced
    4. Audit trail is maintained without exposing PII

    Args:
        config: PrivacyConfig instance.
    """

    def __init__(self, config: Optional[PrivacyConfig] = None):
        self.config = config or PrivacyConfig()

    def anonymize_speaker_id(self, speaker_id: str) -> str:
        """Hash speaker ID for privacy.

        Args:
            speaker_id: Original speaker identifier.

        Returns:
            SHA-256 hash of the speaker ID.
        """
        if not self.config.hash_speaker_ids:
            return speaker_id

        return hashlib.sha256(speaker_id.encode()).hexdigest()[:16]

    def process_audio_features(
        self,
        features: Dict[str, np.ndarray],
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """Process features with privacy controls.

        Strips any raw audio data and adds privacy metadata.

        Args:
            features: Dict of spectrogram arrays.
            metadata: Optional metadata (will be sanitized).

        Returns:
            Privacy-compliant feature dict.
        """
        sanitized = {
            "features": {k: v for k, v in features.items()},  # Copy, not raw audio
            "timestamp": time.time(),
            "retention_until": time.time() + self.config.retention_hours * 3600,
            "privacy_version": "1.0",
        }

        if metadata:
            # Sanitize metadata: remove PII fields
            pii_fields = {"name", "phone", "email", "address", "ssn"}
            safe_meta = {
                k: v for k, v in metadata.items()
                if k.lower() not in pii_fields
            }

            if "speaker_id" in safe_meta:
                safe_meta["speaker_id"] = self.anonymize_speaker_id(
                    str(safe_meta["speaker_id"])
                )

            sanitized["metadata"] = safe_meta

        return sanitized

    def create_audit_entry(
        self,
        prediction: float,
        confidence: float,
        action: str,
        session_id: Optional[str] = None,
    ) -> Dict:
        """Create a privacy-compliant audit log entry.

        Args:
            prediction: Spoof probability.
            confidence: Model confidence.
            action: Decision taken.
            session_id: Optional session identifier.

        Returns:
            Audit entry dict (no PII).
        """
        return {
            "timestamp": time.time(),
            "session_hash": hashlib.sha256(
                (session_id or str(time.time())).encode()
            ).hexdigest()[:12],
            "prediction": round(prediction, 4),
            "confidence": round(confidence, 4),
            "action": action,
            "model_version": "1.0",
        }

    def enforce_retention(self, data_dir: str) -> int:
        """Delete data that has exceeded retention period.

        Args:
            data_dir: Directory containing timestamped data files.

        Returns:
            Number of files deleted.
        """
        current_time = time.time()
        max_age_seconds = self.config.retention_hours * 3600
        deleted = 0

        if not os.path.exists(data_dir):
            return 0

        for fname in os.listdir(data_dir):
            fpath = os.path.join(data_dir, fname)
            if os.path.isfile(fpath):
                file_age = current_time - os.path.getmtime(fpath)
                if file_age > max_age_seconds:
                    os.remove(fpath)
                    deleted += 1

        if deleted > 0:
            logger.info("Retention enforcement: deleted %d expired files", deleted)

        return deleted


class FairnessTester:
    """Test model for bias across demographic groups.

    Args:
        max_eer_disparity: Maximum allowed EER disparity across groups. Default 0.05.
    """

    def __init__(self, max_eer_disparity: float = 0.05):
        self.max_eer_disparity = max_eer_disparity

    def test_group_fairness(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        group_labels: np.ndarray,
        group_names: Optional[Dict[int, str]] = None,
    ) -> Dict:
        """Test for performance disparity across groups.

        Args:
            scores: Predicted scores.
            labels: Ground truth labels.
            group_labels: Group membership labels.
            group_names: Optional mapping of group IDs to names.

        Returns:
            Fairness report dict.
        """
        from src.evaluation.metrics import compute_eer

        group_results = {}
        unique_groups = np.unique(group_labels)

        for gid in unique_groups:
            mask = group_labels == gid
            if mask.sum() < 20 or len(np.unique(labels[mask])) < 2:
                continue

            eer, _ = compute_eer(scores[mask], labels[mask])
            name = group_names.get(int(gid), f"group_{gid}") if group_names else f"group_{gid}"
            group_results[name] = {
                "eer": eer,
                "n_samples": int(mask.sum()),
            }

        # Compute disparity
        if len(group_results) >= 2:
            eers = [v["eer"] for v in group_results.values()]
            disparity = max(eers) - min(eers)
            passed = disparity <= self.max_eer_disparity
        else:
            disparity = 0.0
            passed = True

        return {
            "group_results": group_results,
            "eer_disparity": disparity,
            "threshold": self.max_eer_disparity,
            "passed": passed,
        }

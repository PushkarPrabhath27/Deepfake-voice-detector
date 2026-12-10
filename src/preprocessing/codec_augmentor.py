"""
Codec Augmentor — Standalone Codec Encode/Decode Augmentation
================================================================
Lightweight wrapper providing just the codec encode/decode step from
PhoneChannelSimulator as a standalone augmentation. Used in evaluation
when you want codec-only augmentation without noise/reverb/packet loss.

Author: Pushkal
"""

import logging
from typing import Optional, Tuple

import numpy as np

from src.preprocessing.phone_channel_simulator import PhoneChannelSimulator

logger = logging.getLogger(__name__)


class CodecAugmentor:
    """Apply codec-only augmentation to audio.

    Wraps PhoneChannelSimulator but only applies the codec encode/decode
    step, skipping noise, reverb, and packet loss. Useful for:
    - Evaluation: testing codec robustness in isolation
    - Ablation: measuring codec-only degradation effects

    Args:
        codecs: List of codec names to use.
        codec_weights: Sampling weights for each codec.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        codecs: Optional[list] = None,
        codec_weights: Optional[list] = None,
        seed: int = 42,
    ):
        # Use the simulator with all optional degradations disabled
        self._simulator = PhoneChannelSimulator(
            noise_dir=None,
            codecs=codecs,
            codec_weights=codec_weights,
            noise_prob=0.0,
            reverb_prob=0.0,
            packet_loss_prob=0.0,
            seed=seed,
        )

    def augment(
        self,
        audio: np.ndarray,
        sr: int = 8000,
        codec: Optional[str] = None,
    ) -> Tuple[np.ndarray, str]:
        """Apply codec-only degradation.

        Args:
            audio: Input audio waveform, float32.
            sr: Sample rate of input audio.
            codec: Specific codec to apply. If None, randomly selected.

        Returns:
            Tuple of (degraded_audio, codec_name_used).
        """
        return self._simulator.simulate(audio, orig_sr=sr, codec=codec)

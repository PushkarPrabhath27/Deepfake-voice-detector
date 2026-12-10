"""
Multi-Spectrogram Generator — Unified Feature Extraction Interface
===================================================================
Wraps all three spectrogram extractors and provides a single unified
interface. Thread-safe for use from multiple DataLoader workers.

Author: Pushkal
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import torch

from src.features.mel_extractor import MelExtractor
from src.features.cqt_extractor import CQTExtractor
from src.features.phase_extractor import PhaseExtractor

logger = logging.getLogger(__name__)


class MultiSpectrogramGenerator:
    """Generate all three spectrogram views from a single audio waveform.

    Wraps MelExtractor, CQTExtractor, and PhaseExtractor into a unified
    interface. Each extractor is stateless and uses only numpy/librosa
    operations, making this class inherently thread-safe.

    Args:
        sr: Sample rate. Default 8000.
        mel_kwargs: Optional kwargs to override MelExtractor defaults.
        cqt_kwargs: Optional kwargs to override CQTExtractor defaults.
        phase_kwargs: Optional kwargs to override PhaseExtractor defaults.
    """

    def __init__(
        self,
        sr: int = 8000,
        mel_kwargs: Optional[Dict] = None,
        cqt_kwargs: Optional[Dict] = None,
        phase_kwargs: Optional[Dict] = None,
    ):
        mel_params = {"sr": sr}
        if mel_kwargs:
            mel_params.update(mel_kwargs)

        cqt_params = {"sr": sr}
        if cqt_kwargs:
            cqt_params.update(cqt_kwargs)

        phase_params = {"sr": sr}
        if phase_kwargs:
            phase_params.update(phase_kwargs)

        self.mel_extractor = MelExtractor(**mel_params)
        self.cqt_extractor = CQTExtractor(**cqt_params)
        self.phase_extractor = PhaseExtractor(**phase_params)

    def generate(self, audio: np.ndarray) -> Dict[str, torch.Tensor]:
        """Generate all three spectrograms from audio.

        Args:
            audio: 1D numpy array of shape (segment_samples,) at 8kHz.
                Expected shape: (16000,) for 2-second segments.

        Returns:
            Dict with keys:
                - 'mel': torch.Tensor [1, 128, 201]
                - 'cqt': torch.Tensor [1, 84, 201]
                - 'phase': torch.Tensor [2, 257, 201]
        """
        mel = self.mel_extractor(audio)
        cqt = self.cqt_extractor(audio)
        phase = self.phase_extractor(audio)

        return {
            "mel": mel,
            "cqt": cqt,
            "phase": phase,
        }

    def batch_generate(
        self, audio_list: List[np.ndarray]
    ) -> Dict[str, torch.Tensor]:
        """Process a list of waveforms and return batched tensors.

        Args:
            audio_list: List of 1D numpy arrays, each (segment_samples,).

        Returns:
            Dict with keys:
                - 'mel': torch.Tensor [B, 1, 128, 201]
                - 'cqt': torch.Tensor [B, 1, 84, 201]
                - 'phase': torch.Tensor [B, 2, 257, 201]
        """
        if not audio_list:
            return {
                "mel": torch.zeros(0, 1, 128, 201),
                "cqt": torch.zeros(0, 1, 84, 201),
                "phase": torch.zeros(0, 2, 257, 201),
            }

        results = [self.generate(audio) for audio in audio_list]

        return {
            "mel": torch.stack([r["mel"] for r in results]),
            "cqt": torch.stack([r["cqt"] for r in results]),
            "phase": torch.stack([r["phase"] for r in results]),
        }

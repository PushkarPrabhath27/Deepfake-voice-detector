"""
CQT (Constant-Q Transform) Extractor
=======================================
Computes log-magnitude CQT for harmonic structure analysis.
84 bins covering 7 octaves from A0 (27.5 Hz) with 12 bins per octave.

Author: Pushkal
"""

import logging
from typing import Optional

import librosa
import numpy as np
import torch

logger = logging.getLogger(__name__)

# ── Default Parameters ───────────────────────────────────────────────────────
DEFAULT_SR = 8000
DEFAULT_HOP_LENGTH = 160
DEFAULT_FMIN = 27.5         # A0 note in Hz (7 octaves = 84 bins fit below 4 kHz Nyquist)
DEFAULT_N_BINS = 84         # 7 octaves × 12 bins
DEFAULT_BINS_PER_OCTAVE = 12
DEFAULT_FILTER_SCALE = 1
DEFAULT_TOP_DB = 80.0
DEFAULT_OUTPUT_TIME_FRAMES = 201


class CQTExtractor:
    """Extract Constant-Q Transform spectrogram from audio.

    CQT provides logarithmically-spaced frequency resolution, making it
    ideal for capturing harmonic structure and pitch-related artifacts
    that are characteristic of certain synthesis methods and codecs
    (especially AMR-NB's ACELP coding).

    Args:
        sr: Sample rate. Default 8000.
        hop_length: Hop size. Default 160.
        fmin: Minimum frequency (Hz). Default 27.5 (A0).
        n_bins: Number of CQT frequency bins. Default 84.
        bins_per_octave: Frequency resolution. Default 12.
        filter_scale: Filter length scaling. Default 1.
        top_db: Dynamic range clipping. Default 80.0.
        target_time_frames: Fixed number of output time frames. Default 201.
    """

    def __init__(
        self,
        sr: int = DEFAULT_SR,
        hop_length: int = DEFAULT_HOP_LENGTH,
        fmin: float = DEFAULT_FMIN,
        n_bins: int = DEFAULT_N_BINS,
        bins_per_octave: int = DEFAULT_BINS_PER_OCTAVE,
        filter_scale: int = DEFAULT_FILTER_SCALE,
        top_db: float = DEFAULT_TOP_DB,
        target_time_frames: int = DEFAULT_OUTPUT_TIME_FRAMES,
    ):
        self.sr = sr
        self.hop_length = hop_length
        self.fmin = fmin
        self.n_bins = n_bins
        self.bins_per_octave = bins_per_octave
        self.filter_scale = filter_scale
        self.top_db = top_db
        self.target_time_frames = target_time_frames

    def __call__(self, audio: np.ndarray) -> torch.Tensor:
        """Extract CQT from audio waveform.

        Args:
            audio: 1D numpy array of shape (segment_samples,), float32, 8kHz.

        Returns:
            torch.Tensor of shape [1, 84, 201].
        """
        return self.extract(audio)

    def extract(self, audio: np.ndarray) -> torch.Tensor:
        """Extract CQT spectrogram from audio waveform.

        Args:
            audio: 1D numpy array, float32.

        Returns:
            torch.Tensor of shape [1, n_bins, target_time_frames] = [1, 84, 201].
            Normalized to [0, 1] range.
        """
        # Compute CQT (complex-valued)
        cqt = librosa.cqt(
            y=audio,
            sr=self.sr,
            hop_length=self.hop_length,
            fmin=self.fmin,
            n_bins=self.n_bins,
            bins_per_octave=self.bins_per_octave,
            filter_scale=self.filter_scale,
        )

        # Convert to log magnitude dB
        cqt_db = librosa.amplitude_to_db(
            np.abs(cqt), ref=np.max, top_db=self.top_db
        )

        # Normalize to [0, 1]
        cqt_norm = self._normalize_to_unit(cqt_db)

        # Fix time axis to exact target
        cqt_norm = self._fix_time_axis(cqt_norm)

        # Convert to tensor with channel dimension
        tensor = torch.from_numpy(cqt_norm).float().unsqueeze(0)  # [1, F, T]
        return tensor

    def _normalize_to_unit(self, spec: np.ndarray) -> np.ndarray:
        """Normalize spectrogram to [0, 1] range per sample."""
        spec_min = spec.min()
        spec_max = spec.max()
        denom = spec_max - spec_min
        if denom < 1e-8:
            return np.zeros_like(spec, dtype=np.float32)
        return ((spec - spec_min) / denom).astype(np.float32)

    def _fix_time_axis(self, spec: np.ndarray) -> np.ndarray:
        """Pad or trim time axis to exact target_time_frames."""
        current_t = spec.shape[1]
        if current_t == self.target_time_frames:
            return spec
        elif current_t > self.target_time_frames:
            return spec[:, : self.target_time_frames]
        else:
            pad_width = self.target_time_frames - current_t
            return np.pad(spec, ((0, 0), (0, pad_width)), mode="constant")

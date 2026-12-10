"""
Phase Spectrogram Extractor
=============================
Computes 2-channel phase representation: instantaneous frequency + group delay.

Channel 0 — Instantaneous frequency: finite difference of unwrapped phase
    along the time axis, normalized to [-1, 1] by dividing by π. Bounded,
    stable, and captures phase coherence violations that deepfakes produce.

Channel 1 — Group delay: negative finite difference of phase along the
    frequency axis, with robust percentile normalization to [-1, 1].

Both channels are in the same magnitude range as Mel ([0,1]) and CQT ([0,1]),
ensuring balanced gradient flow through the patch embedding layer.

Author: Pushkal
"""

import logging
from typing import Tuple

import librosa
import numpy as np
import torch

logger = logging.getLogger(__name__)

# ── Default Parameters ───────────────────────────────────────────────────────
DEFAULT_SR = 8000
DEFAULT_N_FFT = 512
DEFAULT_HOP_LENGTH = 160
DEFAULT_WINDOW = "hann"
DEFAULT_N_FREQS = 257       # n_fft/2 + 1
DEFAULT_OUTPUT_TIME_FRAMES = 201


class PhaseExtractor:
    """Extract 2-channel phase spectrogram from audio.

    Produces a dual-channel representation:
        Channel 0: Instantaneous frequency (bounded, normalized to [-1, 1])
        Channel 1: Group delay (robust percentile normalized to [-1, 1])

    Instantaneous frequency = d(unwrapped_phase)/dt, which captures the
    same phase coherence information as raw unwrapped phase but is naturally
    bounded to [-π, π] per frame. This prevents numerical instability that
    occurs with raw unwrapped phase (which grows linearly without bound).

    Group delay reveals phase discontinuities more clearly than raw phase,
    making it particularly effective at detecting synthesis artifacts that
    corrupt phase relationships (e.g., Opus codec's CELT+SILK encoding).

    Output shape: [2, n_freqs, target_time_frames] = [2, 257, 201]

    Args:
        sr: Sample rate. Default 8000.
        n_fft: FFT window size. Default 512.
        hop_length: Hop size. Default 160.
        window: Window function. Default 'hann'.
        target_time_frames: Fixed output time frames. Default 201.
    """

    def __init__(
        self,
        sr: int = DEFAULT_SR,
        n_fft: int = DEFAULT_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
        window: str = DEFAULT_WINDOW,
        target_time_frames: int = DEFAULT_OUTPUT_TIME_FRAMES,
    ):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = window
        self.n_freqs = n_fft // 2 + 1
        self.target_time_frames = target_time_frames

    def __call__(self, audio: np.ndarray) -> torch.Tensor:
        """Extract phase spectrogram from audio waveform.

        Args:
            audio: 1D numpy array of shape (segment_samples,), float32, 8kHz.

        Returns:
            torch.Tensor of shape [2, 257, 201].
        """
        return self.extract(audio)

    def extract(self, audio: np.ndarray) -> torch.Tensor:
        """Extract 2-channel phase spectrogram.

        Args:
            audio: 1D numpy array, float32.

        Returns:
            torch.Tensor of shape [2, n_freqs, target_time_frames].
            Channel 0: Instantaneous frequency (normalized to [-1, 1])
            Channel 1: Group delay (robust percentile normalized to [-1, 1])
        """
        # Compute STFT (complex-valued)
        stft = librosa.stft(
            y=audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
        )
        # stft shape: [n_freqs, time_frames]

        # ── Channel 0: Instantaneous frequency ──────────────────────────
        phase = np.angle(stft)
        unwrapped_phase = np.unwrap(phase, axis=1)  # Unwrap along time axis

        # Instantaneous frequency = finite difference of unwrapped phase
        # along time axis. This is bounded to [-π, π] per frame.
        inst_freq = np.diff(
            unwrapped_phase, axis=1,
            prepend=unwrapped_phase[:, :1],
        )
        # Normalize to [-1, 1] by dividing by π
        inst_freq_norm = (inst_freq / np.pi).astype(np.float32)

        # ── Channel 1: Group delay ──────────────────────────────────────
        group_delay = self._compute_group_delay(phase)

        # Robust percentile normalization for group delay
        group_delay_norm = self._robust_normalize(group_delay)

        # ── Fix time axis ────────────────────────────────────────────────
        inst_freq_norm = self._fix_time_axis(inst_freq_norm)
        group_delay_norm = self._fix_time_axis(group_delay_norm)

        # ── Stack into 2-channel tensor ──────────────────────────────────
        combined = np.stack(
            [inst_freq_norm, group_delay_norm], axis=0
        )  # [2, F, T]

        tensor = torch.from_numpy(combined).float()
        return tensor

    def _compute_group_delay(self, phase: np.ndarray) -> np.ndarray:
        """Compute group delay as finite difference of phase along frequency.

        Group delay = -d(phase)/d(omega), approximated via finite difference
        along the frequency axis.

        Args:
            phase: Instantaneous phase [n_freqs, time_frames].

        Returns:
            Group delay array [n_freqs, time_frames].
        """
        # Finite difference along frequency axis (axis=0)
        # Use central difference for interior points
        group_delay = np.zeros_like(phase)

        if phase.shape[0] >= 3:
            # Central difference for interior points
            group_delay[1:-1, :] = -(phase[2:, :] - phase[:-2, :]) / 2.0
            # Forward/backward difference for boundary
            group_delay[0, :] = -(phase[1, :] - phase[0, :])
            group_delay[-1, :] = -(phase[-1, :] - phase[-2, :])
        elif phase.shape[0] == 2:
            group_delay[0, :] = -(phase[1, :] - phase[0, :])
            group_delay[1, :] = group_delay[0, :]
        # Single frequency bin: group delay is 0

        return group_delay


    @staticmethod
    def _robust_normalize(
        data: np.ndarray,
        low_percentile: float = 1.0,
        high_percentile: float = 99.0,
    ) -> np.ndarray:
        """Robust percentile normalization to [-1, 1].

        Uses 1st and 99th percentiles instead of min/max to handle
        outliers from phase discontinuities.

        Args:
            data: Input array.
            low_percentile: Lower percentile for clipping.
            high_percentile: Upper percentile for clipping.

        Returns:
            Array normalized to [-1, 1].
        """
        p_low = np.percentile(data, low_percentile)
        p_high = np.percentile(data, high_percentile)
        denom = p_high - p_low

        if denom < 1e-8:
            return np.zeros_like(data, dtype=np.float32)

        # Clip to percentile range, then scale
        clipped = np.clip(data, p_low, p_high)
        normalized = 2.0 * (clipped - p_low) / denom - 1.0
        return normalized.astype(np.float32)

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

"""
Mel Spectrogram Extractor
==========================
Computes log-power Mel spectrogram for telephone-quality audio.
Optimized for 8kHz sample rate with 128 mel bands.

Author: Pushkal
"""

import logging
from typing import Optional, Tuple

import librosa
import numpy as np
import torch

logger = logging.getLogger(__name__)

# ── Default Parameters (from base_config.yaml) ──────────────────────────────
DEFAULT_SR = 8000
DEFAULT_N_FFT = 512
DEFAULT_HOP_LENGTH = 160
DEFAULT_N_MELS = 128
DEFAULT_FMIN = 0
DEFAULT_FMAX = 4000
DEFAULT_POWER = 2.0
DEFAULT_WINDOW = "hann"
DEFAULT_TOP_DB = 80.0
DEFAULT_OUTPUT_TIME_FRAMES = 201


class MelExtractor:
    """Extract log-power Mel spectrogram from audio waveform.

    Computes a normalized Mel spectrogram suitable for input to transformer
    branch. The output is a fixed-size 2D tensor of shape [n_mels, time_frames].

    Args:
        sr: Sample rate in Hz. Default 8000.
        n_fft: FFT window size. Default 512 (64ms at 8kHz).
        hop_length: Hop size in samples. Default 160 (20ms at 8kHz).
        n_mels: Number of Mel filter banks. Default 128.
        fmin: Minimum frequency for Mel filter. Default 0.
        fmax: Maximum frequency for Mel filter. Default 4000.
        power: Exponent for power spectrogram. Default 2.0.
        window: Window function name. Default 'hann'.
        top_db: Dynamic range in dB. Default 80.0.
        target_time_frames: Fixed number of time frames in output. Default 201.
    """

    def __init__(
        self,
        sr: int = DEFAULT_SR,
        n_fft: int = DEFAULT_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
        n_mels: int = DEFAULT_N_MELS,
        fmin: float = DEFAULT_FMIN,
        fmax: float = DEFAULT_FMAX,
        power: float = DEFAULT_POWER,
        window: str = DEFAULT_WINDOW,
        top_db: float = DEFAULT_TOP_DB,
        target_time_frames: int = DEFAULT_OUTPUT_TIME_FRAMES,
    ):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.power = power
        self.window = window
        self.top_db = top_db
        self.target_time_frames = target_time_frames

    def __call__(self, audio: np.ndarray) -> torch.Tensor:
        """Extract Mel spectrogram from audio waveform.

        Args:
            audio: 1D numpy array of shape (segment_samples,), float32, 8kHz.

        Returns:
            torch.Tensor of shape [1, n_mels, target_time_frames] = [1, 128, 201].
            Channel dim is added for consistency with CNN-style input.
        """
        return self.extract(audio)

    def extract(self, audio: np.ndarray) -> torch.Tensor:
        """Extract Mel spectrogram from audio waveform.

        Args:
            audio: 1D numpy array of shape (segment_samples,), float32.

        Returns:
            torch.Tensor of shape [1, 128, 201], normalized to [0, 1].
        """
        # Compute power Mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax,
            power=self.power,
            window=self.window,
        )

        # Convert to log dB scale
        mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=self.top_db)

        # Normalize to [0, 1]
        mel_norm = self._normalize_to_unit(mel_db)

        # Pad or trim time axis to exact target frames
        mel_norm = self._fix_time_axis(mel_norm)

        # Convert to tensor and add channel dimension
        tensor = torch.from_numpy(mel_norm).float().unsqueeze(0)  # [1, F, T]
        return tensor

    @staticmethod
    def extract_static(
        audio: np.ndarray,
        sr: int = DEFAULT_SR,
        n_fft: int = DEFAULT_N_FFT,
        hop_length: int = DEFAULT_HOP_LENGTH,
        n_mels: int = DEFAULT_N_MELS,
        fmin: float = DEFAULT_FMIN,
        fmax: float = DEFAULT_FMAX,
    ) -> np.ndarray:
        """Static method for use in ONNX export preprocessing.

        Args:
            audio: 1D audio array.
            sr: Sample rate.
            n_fft: FFT size.
            hop_length: Hop size.
            n_mels: Number of mel bands.
            fmin: Minimum frequency.
            fmax: Maximum frequency.

        Returns:
            Mel spectrogram as numpy array [n_mels, time].
        """
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length,
            n_mels=n_mels, fmin=fmin, fmax=fmax, power=2.0,
        )
        return librosa.power_to_db(mel_spec, ref=np.max, top_db=80.0)

    def _normalize_to_unit(self, spec: np.ndarray) -> np.ndarray:
        """Normalize spectrogram to [0, 1] range per sample.

        Args:
            spec: 2D spectrogram array [F, T].

        Returns:
            Normalized array in [0, 1].
        """
        spec_min = spec.min()
        spec_max = spec.max()
        denom = spec_max - spec_min
        if denom < 1e-8:
            return np.zeros_like(spec, dtype=np.float32)
        return ((spec - spec_min) / denom).astype(np.float32)

    def _fix_time_axis(self, spec: np.ndarray) -> np.ndarray:
        """Pad or trim time axis to exact target_time_frames.

        Args:
            spec: 2D array [F, T].

        Returns:
            Array [F, target_time_frames].
        """
        current_t = spec.shape[1]
        if current_t == self.target_time_frames:
            return spec
        elif current_t > self.target_time_frames:
            return spec[:, : self.target_time_frames]
        else:
            pad_width = self.target_time_frames - current_t
            return np.pad(spec, ((0, 0), (0, pad_width)), mode="constant")

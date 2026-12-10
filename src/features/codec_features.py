"""
Task 3.1 — CodecFeatureExtractor: Waveform-Level Codec Features
===============================================================
151-dimension feature vector computed from RAW WAVEFORM before any normalization.
These features are physically meaningful and distinguishable across codecs:
  - G711u/G711a: hard 4kHz cutoff, mu-law/A-law companding artifacts
  - AMR-NB/GSM-FR: parametric encoding, silence insertion descriptor
  - Opus: hybrid SILK+CELT, soft high-frequency rolloff

CRITICAL: All features are computed BEFORE normalization.
          Per-sample min-max normalization in the Mel pipeline destroys the
          absolute energy information these features depend on.

Author: CIA-FG Engineering
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
TARGET_SR          = 8_000      # All audio resampled to 8kHz (telephone standard)
N_MELS             = 128        # Mel bands for unnormalized mel feature
N_MFCC             = 16         # Number of MFCC coefficients
NOISE_FLOOR_PCT    = 0.01       # 1% of max energy = noise floor for bandwidth detection
SILENCE_PERCENTILE = 5          # 5th percentile energy = silence threshold
N_FEATURES         = 151        # 128 + 1 + 3 + 1 + 1 + 16 + 1 = 151


class CodecFeatureExtractor:
    """
    Extracts 151-dimensional waveform-level features designed for codec identification.

    These features are computed from the raw audio BEFORE any normalization.
    They capture physical properties of codec compression that are erased by
    the per-sample min-max normalization used in the spectrogram pipeline.

    Feature layout:
        [0:128]    unnormalized_mel_means      (128,)
        [128]      bandwidth_cutoff_bin        (1,)
        [129:132]  spectral_rolloff_50_85_95   (3,)
        [132]      high_freq_slope             (1,)
        [133]      silence_energy_ratio        (1,)
        [134:150]  mfcc_mean                  (16,)
        [150]      zero_crossing_rate          (1,)

    Args:
        target_sr: Sample rate to resample audio to. Defaults to 8000 Hz.
        n_mels:    Number of Mel filterbank channels. Defaults to 128.
        n_mfcc:    Number of MFCC coefficients. Defaults to 16.
    """

    def __init__(
        self,
        target_sr: int = TARGET_SR,
        n_mels:    int = N_MELS,
        n_mfcc:    int = N_MFCC,
    ) -> None:
        if not LIBROSA_AVAILABLE:
            raise ImportError("librosa is required. Install with: pip install librosa")
        self.target_sr = target_sr
        self.n_mels    = n_mels
        self.n_mfcc    = n_mfcc
        self.n_features = n_mels + 1 + 3 + 1 + 1 + n_mfcc + 1  # = 151 for defaults

    def extract(self, wav_path: str | Path) -> np.ndarray:
        """
        Extract 151-dimensional codec feature vector from a .wav/.mp3/.flac file.

        Args:
            wav_path: Path to the audio file.

        Returns:
            Feature vector of shape (151,) in float32.

        Raises:
            FileNotFoundError: If wav_path does not exist.
            ValueError:        If audio is silent or too short.
        """
        wav_path = Path(wav_path)
        if not wav_path.exists():
            raise FileNotFoundError(f"Audio file not found: {wav_path}")

        y, sr = librosa.load(str(wav_path), sr=self.target_sr, mono=True)

        if len(y) < sr * 0.5:
            raise ValueError(f"Audio too short (<0.5s): {wav_path}")

        if np.abs(y).max() < 1e-8:
            log.warning(f"Silent audio detected: {wav_path} — returning zeros")
            return np.zeros(self.n_features, dtype=np.float32)

        features = np.concatenate([
            self._unnormalized_mel_means(y, sr),        # 128
            [self._bandwidth_cutoff_bin(y, sr)],        #   1
            self._spectral_rolloffs(y, sr),             #   3
            [self._high_freq_slope(y, sr)],             #   1
            [self._silence_energy_ratio(y, sr)],        #   1
            self._mfcc_mean(y, sr),                     #  16
            [self._zero_crossing_rate(y, sr)],          #   1
        ]).astype(np.float32)

        assert features.shape[0] == self.n_features, (
            f"Feature dimension mismatch: expected {self.n_features}, got {features.shape[0]}"
        )
        return features

    def extract_from_array(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Extract features from a pre-loaded audio array.

        Args:
            y:  Audio waveform array (mono).
            sr: Sample rate of y.

        Returns:
            Feature vector of shape (151,) in float32.
        """
        if sr != self.target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.target_sr)

        if np.abs(y).max() < 1e-8:
            return np.zeros(self.n_features, dtype=np.float32)

        return np.concatenate([
            self._unnormalized_mel_means(y, self.target_sr),
            [self._bandwidth_cutoff_bin(y, self.target_sr)],
            self._spectral_rolloffs(y, self.target_sr),
            [self._high_freq_slope(y, self.target_sr)],
            [self._silence_energy_ratio(y, self.target_sr)],
            self._mfcc_mean(y, self.target_sr),
            [self._zero_crossing_rate(y, self.target_sr)],
        ]).astype(np.float32)

    # ── Feature Functions ──────────────────────────────────────────────────────

    def _unnormalized_mel_means(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Feature 1: Per-band mean energy from unnormalized Mel spectrogram.

        CRITICAL: DO NOT normalize. Codec bitrate differences produce distinct
        absolute energy levels that distinguish G711 (low bitrate, low energy above
        3.4kHz) from Opus (high bitrate, energy preserved above 4kHz).

        Returns: shape (128,)
        """
        mel = librosa.feature.melspectrogram(
            y=y, sr=sr,
            n_fft=512, hop_length=160, n_mels=self.n_mels,
            fmin=0, fmax=sr // 2, power=2.0,
        )
        return mel.mean(axis=1).astype(np.float32)

    def _bandwidth_cutoff_bin(self, y: np.ndarray, sr: int) -> float:
        """
        Feature 2: First Mel bin where energy drops to noise floor.

        G711/AMR-NB/GSM-FR have hard bandwidth limits at 3.4kHz (half of 8kHz).
        Opus can extend to 24kHz. This is the single most discriminative feature.

        Returns: scalar float (bin index 0–127)
        """
        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=512, hop_length=160, n_mels=self.n_mels, power=2.0,
        )
        energy_profile = mel.mean(axis=1)                  # [128]
        max_energy     = float(energy_profile.max()) + 1e-12
        noise_floor    = max_energy * NOISE_FLOOR_PCT

        # Find last bin above noise floor (codec bandwidth limit)
        above_floor = np.where(energy_profile > noise_floor)[0]
        if len(above_floor) == 0:
            return 0.0
        return float(above_floor[-1]) / self.n_mels        # normalize to [0, 1]

    def _spectral_rolloffs(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Feature 3: Spectral rolloff at 50%, 85%, 95% energy fractions.

        Codec bandwidth directly determines rolloff shape.
        Hard-cutoff codecs (G711) have steep rolloff; soft-cutoff (Opus) gradual.

        Returns: shape (3,) — frequencies as fraction of Nyquist
        """
        nyquist = sr / 2.0
        rolloffs = []
        for roll_percent in (0.50, 0.85, 0.95):
            rf = librosa.feature.spectral_rolloff(
                y=y, sr=sr, n_fft=512, hop_length=160,
                roll_percent=roll_percent,
            )
            rolloffs.append(float(rf.mean()) / nyquist)    # normalize to [0, 1]
        return np.array(rolloffs, dtype=np.float32)

    def _high_freq_slope(self, y: np.ndarray, sr: int) -> float:
        """
        Feature 4: Linear regression slope of log-energy in upper Mel bins [64–127].

        G711 has a hard cutoff (steep negative slope near 4kHz Mel band).
        Opus has a gentle rolloff (shallow negative slope).

        Returns: scalar float (slope)
        """
        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=512, hop_length=160, n_mels=self.n_mels, power=2.0,
        )
        energy  = mel.mean(axis=1)                        # [128]
        hi_bins = np.arange(64, self.n_mels)
        hi_nrg  = np.log1p(energy[64:])                  # log-energy for linearity

        if len(hi_bins) < 2:
            return 0.0

        # Linear regression via least-squares
        A = np.vstack([hi_bins, np.ones(len(hi_bins))]).T
        slope, _ = np.linalg.lstsq(A, hi_nrg, rcond=None)[0]
        return float(slope)

    def _silence_energy_ratio(self, y: np.ndarray, sr: int) -> float:
        """
        Feature 5: Mean energy in silence frames / mean energy in speech frames.

        AMR-NB uses Silence Insertion Descriptor (SID) — distinctive low-variance
        silence frames with specific comfort noise characteristics.

        Returns: scalar float in [0, 1]
        """
        hop_length = 160
        frame_energy = np.array([
            float(np.sum(y[i:i + hop_length] ** 2))
            for i in range(0, len(y) - hop_length, hop_length)
        ])
        if len(frame_energy) == 0:
            return 0.0

        silence_thresh = float(np.percentile(frame_energy, SILENCE_PERCENTILE))
        silence_frames = frame_energy[frame_energy <= silence_thresh]
        speech_frames  = frame_energy[frame_energy > silence_thresh]

        if len(speech_frames) == 0:
            return 1.0    # all silence

        mean_silence = float(silence_frames.mean()) if len(silence_frames) > 0 else 0.0
        mean_speech  = float(speech_frames.mean())
        return float(np.clip(mean_silence / (mean_speech + 1e-12), 0.0, 1.0))

    def _mfcc_mean(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Feature 6: Mean of first 16 MFCC coefficients.

        Codec-specific compression artifacts manifest as distinctive patterns
        in the cepstral domain. G711 quantization noise affects high-order MFCCs.

        Returns: shape (16,)
        """
        mfcc = librosa.feature.mfcc(
            y=y, sr=sr, n_mfcc=self.n_mfcc,
            n_fft=512, hop_length=160,
        )
        return mfcc.mean(axis=1).astype(np.float32)

    def _zero_crossing_rate(self, y: np.ndarray, sr: int) -> float:
        """
        Feature 7: Mean zero-crossing rate across all frames.

        AMR-NB codec modes (12.2, 10.2, 7.95 kbps) affect the spectral shape
        differently, which shows up in ZCR patterns.

        Returns: scalar float
        """
        zcr = librosa.feature.zero_crossing_rate(
            y=y, frame_length=512, hop_length=160,
        )
        return float(zcr.mean())


# ── Additional discriminative features (Task 3.3 fallback) ─────────────────────

def companding_ratio(y: np.ndarray) -> float:
    """
    Task 3.3 fallback: Ratio of positive to negative sample values.
    A-law vs mu-law companding have different asymmetries in the waveform.

    Args:
        y: Raw waveform array.

    Returns:
        Ratio float.
    """
    pos = np.sum(y > 0) + 1e-12
    neg = np.sum(y < 0) + 1e-12
    return float(pos / neg)


def frame_energy_variance(y: np.ndarray, hop_length: int = 160) -> float:
    """
    Task 3.3 fallback: Variance of per-frame energy.
    AMR-NB DTX causes distinctive low-variance silence periods.

    Args:
        y:          Raw waveform array.
        hop_length: Frame hop in samples.

    Returns:
        Variance float.
    """
    energies = [
        float(np.sum(y[i:i + hop_length] ** 2))
        for i in range(0, len(y) - hop_length, hop_length)
    ]
    return float(np.var(energies)) if energies else 0.0


def spectral_flatness(y: np.ndarray, sr: int, n_fft: int = 512) -> float:
    """
    Task 3.3 fallback: Spectral flatness (Wiener entropy).
    Codec artifacts affect the ratio of geometric-to-arithmetic mean of spectrum.

    Args:
        y:     Raw waveform array.
        sr:    Sample rate.
        n_fft: FFT window size.

    Returns:
        Mean spectral flatness float.
    """
    import librosa
    sf = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=160)
    return float(sf.mean())

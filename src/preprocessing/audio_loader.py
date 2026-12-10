"""
Audio Loader — Production-Grade Audio File Loading
====================================================
Handles all edge cases: stereo-to-mono, variable-length padding/cropping,
corrupt files, and supports both training (random crop) and evaluation
(center crop) modes.

Author: Pushkal
"""

import logging
from typing import Optional

import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def load_audio(
    filepath: str,
    sample_rate: int = 8000,
    segment_samples: int = 16000,
    is_training: bool = True,
    normalize: bool = True,
    seed: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Load and preprocess an audio file for the detection pipeline.

    Loads audio from any format supported by librosa/soundfile, resamples
    to the target sample rate, crops or pads to exact segment length, and
    optionally normalizes amplitude.

    Args:
        filepath: Path to the audio file (wav, flac, mp3, ogg, etc.).
        sample_rate: Target sample rate in Hz. Default 8000 (telephone).
        segment_samples: Exact number of output samples. Default 16000
            (2 seconds at 8kHz).
        is_training: If True, use random crop for data augmentation.
            If False, use center crop for deterministic evaluation.
        normalize: If True, peak-normalize audio to [-1, 1] range.
        seed: Optional random seed for reproducible random crops.

    Returns:
        Numpy array of shape (segment_samples,) with dtype float32,
        or None if the file is corrupt or unreadable.

    Raises:
        No exceptions are raised — corrupt files return None with a
        logged warning.
    """
    try:
        # ── Load raw audio ───────────────────────────────────────────────
        # Use librosa with soundfile backend for maximum format support.
        # sr=None loads at native sample rate (we resample below).
        audio, orig_sr = librosa.load(filepath, sr=None, mono=False)

        # ── Stereo to mono ───────────────────────────────────────────────
        if audio.ndim > 1:
            audio = librosa.to_mono(audio)

        # ── Validate audio content ───────────────────────────────────────
        if len(audio) == 0:
            logger.warning("Empty audio file: %s", filepath)
            return None

        if np.all(audio == 0):
            logger.warning("All-silence audio file: %s", filepath)
            # Still process it — silence is a valid edge case for the model

        # ── Resample to target sample rate ───────────────────────────────
        if orig_sr != sample_rate:
            audio = librosa.resample(
                audio,
                orig_sr=orig_sr,
                target_sr=sample_rate,
                res_type="kaiser_best",
            )

        # ── Crop or pad to exact segment length ─────────────────────────
        audio = _crop_or_pad(
            audio,
            segment_samples=segment_samples,
            is_training=is_training,
            seed=seed,
        )

        # ── Peak normalization ───────────────────────────────────────────
        if normalize:
            audio = _peak_normalize(audio)

        return audio.astype(np.float32)

    except Exception as e:
        logger.warning(
            "Failed to load audio file '%s': %s", filepath, str(e)
        )
        return None


def _crop_or_pad(
    audio: np.ndarray,
    segment_samples: int,
    is_training: bool,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Crop or zero-pad audio to exact segment length.

    Args:
        audio: Input audio array of arbitrary length.
        segment_samples: Target number of samples.
        is_training: If True, random crop. If False, center crop.
        seed: Optional seed for reproducible random crops.

    Returns:
        Audio array of exactly segment_samples length.
    """
    current_length = len(audio)

    if current_length == segment_samples:
        # Perfect length — no modification needed
        return audio

    elif current_length > segment_samples:
        # ── Crop ─────────────────────────────────────────────────────
        if is_training:
            # Random crop for training augmentation
            rng = np.random.RandomState(seed) if seed is not None else np.random
            max_start = current_length - segment_samples
            start = rng.randint(0, max_start + 1)
        else:
            # Center crop for deterministic evaluation
            start = (current_length - segment_samples) // 2
        return audio[start : start + segment_samples]

    else:
        # ── Zero-pad ─────────────────────────────────────────────────
        # Pad symmetrically (front and back) for center alignment
        pad_total = segment_samples - current_length
        pad_front = pad_total // 2
        pad_back = pad_total - pad_front
        return np.pad(audio, (pad_front, pad_back), mode="constant", constant_values=0.0)


def _peak_normalize(audio: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize audio to peak amplitude of 1.0.

    Args:
        audio: Input audio array.
        eps: Small constant to prevent division by zero for silent audio.

    Returns:
        Peak-normalized audio in [-1, 1] range.
    """
    peak = np.max(np.abs(audio))
    if peak > eps:
        audio = audio / peak
    return audio


def load_audio_batch(
    filepaths: list,
    sample_rate: int = 8000,
    segment_samples: int = 16000,
    is_training: bool = True,
    normalize: bool = True,
) -> list:
    """Load a batch of audio files.

    Args:
        filepaths: List of file paths.
        sample_rate: Target sample rate.
        segment_samples: Target segment length.
        is_training: Training or evaluation mode.
        normalize: Whether to peak-normalize.

    Returns:
        List of numpy arrays (None entries for corrupt files are filtered).
    """
    results = []
    for fp in filepaths:
        audio = load_audio(
            fp,
            sample_rate=sample_rate,
            segment_samples=segment_samples,
            is_training=is_training,
            normalize=normalize,
        )
        if audio is not None:
            results.append(audio)
        else:
            logger.warning("Skipping corrupt file in batch: %s", fp)
    return results

"""
PyTorch Dataset — DeepFake Voice Detection Dataset
====================================================
Reads from JSON manifests and applies the full phone channel simulation
pipeline during __getitem__ (on-the-fly augmentation). Generates all three
spectrograms (Mel, CQT, Phase) per sample.

Author: Pushkal
"""

import gc
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from src.preprocessing.audio_loader import load_audio
from src.preprocessing.phone_channel_simulator import (
    CODEC_INDEX,
    PhoneChannelSimulator,
)

logger = logging.getLogger(__name__)

# Feature extraction imports are deferred to avoid circular imports
# and to allow the dataset to be instantiated before feature extractors


class DeepFakeVoiceDataset(Dataset):
    """PyTorch Dataset for deepfake voice detection.

    Reads samples from a JSON manifest, loads audio on-the-fly, applies
    phone channel simulation, and extracts three spectrogram views.

    Args:
        manifest_path: Path to the JSON manifest file.
        is_training: If True, enables augmentation and random crop.
        sample_rate: Target sample rate. Default 8000.
        segment_samples: Exact number of samples per audio segment. Default 16000.
        noise_dir: Path to MUSAN noise library for augmentation.
        phone_sim_config: Optional dict of PhoneChannelSimulator kwargs.
        feature_extractor: Optional MultiSpectrogramGenerator instance.
            If None, features are not extracted (raw audio returned).
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        manifest_path: str,
        is_training: bool = True,
        sample_rate: int = 8000,
        segment_samples: int = 16000,
        noise_dir: Optional[str] = None,
        phone_sim_config: Optional[Dict] = None,
        feature_extractor=None,
        seed: int = 42,
    ):
        self.is_training = is_training
        self.sample_rate = sample_rate
        self.segment_samples = segment_samples
        self.feature_extractor = feature_extractor
        self.seed = seed

        # ── Load manifest ────────────────────────────────────────────────
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.samples: List[Dict] = json.load(f)
        logger.info(
            "Loaded %d samples from %s (training=%s)",
            len(self.samples),
            manifest_path,
            is_training,
        )

        # ── Phone channel simulator ──────────────────────────────────────
        self.phone_sim: Optional[PhoneChannelSimulator] = None
        if is_training:
            sim_kwargs = phone_sim_config or {}
            sim_kwargs.setdefault("noise_dir", noise_dir)
            sim_kwargs.setdefault("seed", seed)
            self.phone_sim = PhoneChannelSimulator(**sim_kwargs)

        # ── Class weights for sampler ────────────────────────────────────
        self._labels = [s["label"] for s in self.samples]

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Optional[Dict[str, torch.Tensor]]:
        """Load and process a single sample.

        Args:
            idx: Sample index.

        Returns:
            Dictionary with keys:
                - 'mel': torch.Tensor [1, 128, 201]
                - 'cqt': torch.Tensor [1, 84, 201]
                - 'phase': torch.Tensor [2, 257, 201]
                - 'label': torch.Tensor scalar int (0=real, 1=fake)
                - 'codec_label': torch.Tensor scalar int (0-4)
                - 'filepath': str
            Returns None if the sample is corrupt (DataLoader collate
            function should handle this).
        """
        sample = self.samples[idx]
        filepath = sample["filepath"]
        label = sample["label"]

        # ── Load audio ────────────────────────────────────────────────
        audio = load_audio(
            filepath,
            sample_rate=self.sample_rate,
            segment_samples=self.segment_samples,
            is_training=self.is_training,
            seed=self.seed + idx,  # Per-sample deterministic seed
        )

        if audio is None:
            # Return a zero-filled sample as fallback
            return self._create_zero_sample(label, filepath)

        # ── Apply phone channel simulation ────────────────────────────
        codec_name = "g711_ulaw"  # Default codec label
        if self.is_training and self.phone_sim is not None:
            audio, codec_name = self.phone_sim.simulate(
                audio, orig_sr=self.sample_rate
            )
            # Ensure audio length matches after codec processing
            if len(audio) != self.segment_samples:
                if len(audio) > self.segment_samples:
                    audio = audio[: self.segment_samples]
                else:
                    audio = np.pad(
                        audio,
                        (0, self.segment_samples - len(audio)),
                        mode="constant",
                    )

        codec_label = CODEC_INDEX.get(codec_name, 0)

        # ── Extract features ──────────────────────────────────────────
        if self.feature_extractor is not None:
            features = self.feature_extractor.generate(audio)
            mel = features["mel"]
            cqt = features["cqt"]
            phase = features["phase"]
        else:
            # Return dummy features if no extractor provided
            mel = torch.zeros(1, 128, 201, dtype=torch.float32)
            cqt = torch.zeros(1, 84, 201, dtype=torch.float32)
            phase = torch.zeros(2, 257, 201, dtype=torch.float32)

        # ── Clean up memory ───────────────────────────────────────────
        del audio
        gc.collect()

        return {
            "mel": mel,
            "cqt": cqt,
            "phase": phase,
            "label": torch.tensor(label, dtype=torch.long),
            "codec_label": torch.tensor(codec_label, dtype=torch.long),
            "filepath": filepath,
        }

    def _create_zero_sample(
        self, label: int, filepath: str
    ) -> Dict[str, torch.Tensor]:
        """Create a zero-filled sample as fallback for corrupt files.

        Args:
            label: Sample label.
            filepath: Original filepath for debugging.

        Returns:
            Zero-filled sample dict.
        """
        logger.debug("Creating zero sample for corrupt file: %s", filepath)
        return {
            "mel": torch.zeros(1, 128, 201, dtype=torch.float32),
            "cqt": torch.zeros(1, 84, 201, dtype=torch.float32),
            "phase": torch.zeros(2, 257, 201, dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.long),
            "codec_label": torch.tensor(0, dtype=torch.long),
            "filepath": filepath,
        }

    def get_sampler(self) -> WeightedRandomSampler:
        """Create a WeightedRandomSampler for 50/50 class balance.

        Returns:
            WeightedRandomSampler that oversamples the minority class
            to ensure equal representation in every batch.
        """
        label_counts = np.bincount(self._labels)
        # Weight = 1 / class_count (inverse frequency)
        class_weights = 1.0 / label_counts.astype(np.float64)
        sample_weights = [class_weights[label] for label in self._labels]
        sample_weights = torch.DoubleTensor(sample_weights)

        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(self.samples),
            replacement=True,
        )

    @staticmethod
    def validate_no_attack_leakage(
        train_manifest_path: str,
        test_manifest_path: str,
    ) -> bool:
        """Check that no attack types leak between train and test splits.

        Ensures dataset integrity by verifying that the test set does not
        contain attack types seen during training. This prevents the model
        from memorizing attack-specific patterns instead of learning
        generalizable deepfake detection features.

        Args:
            train_manifest_path: Path to training manifest JSON.
            test_manifest_path: Path to test manifest JSON.

        Returns:
            True if no leakage detected.

        Raises:
            ValueError: If attack type leakage is detected.
        """
        with open(train_manifest_path, "r", encoding="utf-8") as f:
            train_samples = json.load(f)
        with open(test_manifest_path, "r", encoding="utf-8") as f:
            test_samples = json.load(f)

        # Check if attack_type field exists
        train_attacks = {s.get("attack_type") for s in train_samples if s.get("attack_type")}
        test_attacks = {s.get("attack_type") for s in test_samples if s.get("attack_type")}

        if not train_attacks or not test_attacks:
            logger.info(
                "Skipping attack leakage check: attack_type field not present in manifests"
            )
            return True

        overlap = train_attacks & test_attacks
        if overlap:
            raise ValueError(
                f"Attack type leakage detected! {len(overlap)} attack types appear in "
                f"both train and test: {sorted(overlap)}. Ensure test set only uses "
                f"unseen attack types for proper evaluation."
            )

        logger.info(
            "No attack leakage: train has %d types, test has %d types, 0 overlap",
            len(train_attacks), len(test_attacks),
        )
        return True


def collate_fn_skip_none(batch: List[Optional[Dict]]) -> Dict[str, torch.Tensor]:
    """Custom collate function that filters out None samples.

    Args:
        batch: List of sample dicts, some may be None.

    Returns:
        Collated batch dict with stacked tensors.
    """
    # Filter out None entries
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        # Return empty batch — trainer should handle gracefully
        return {
            "mel": torch.zeros(0, 1, 128, 201),
            "cqt": torch.zeros(0, 1, 84, 201),
            "phase": torch.zeros(0, 2, 257, 201),
            "label": torch.zeros(0, dtype=torch.long),
            "codec_label": torch.zeros(0, dtype=torch.long),
            "filepath": [],
        }

    return {
        "mel": torch.stack([b["mel"] for b in batch]),
        "cqt": torch.stack([b["cqt"] for b in batch]),
        "phase": torch.stack([b["phase"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "codec_label": torch.stack([b["codec_label"] for b in batch]),
        "filepath": [b["filepath"] for b in batch],
    }

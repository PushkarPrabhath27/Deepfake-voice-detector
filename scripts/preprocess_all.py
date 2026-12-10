"""
Dataset Manifest Builder — Preprocess All Raw Audio
=====================================================
Scans raw audio files from ASVspoof 2019, ASVspoof 2021, and LibriSpeech,
parses protocol files for labels, and creates speaker-disjoint JSON manifests.

Designed to work both locally and on Kaggle (pass --data-root to point to
the Kaggle input directory).

Usage:
    python scripts/preprocess_all.py --data-root /kaggle/input

Author: Pushkal
"""

import argparse
import json
import logging
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ── Constants ────────────────────────────────────────────────────────────────
DEFAULT_SEED = 42
TRAIN_SIZE = 175000
VAL_SIZE = 25000
TEST_SIZE = 50000


def parse_asvspoof2019_protocol(
    protocol_path: str,
    audio_dir: str,
) -> List[Dict]:
    """Parse ASVspoof 2019 LA protocol file.

    Protocol format: SPEAKER_ID AUDIO_FILE_ID - ATTACK_TYPE LABEL
    Example: LA_0001 LA_E_1000001 - A01 spoof

    Args:
        protocol_path: Path to the protocol .txt file.
        audio_dir: Directory containing the audio files.

    Returns:
        List of sample dicts with filepath, label, speaker_id, attack_type.
    """
    samples = []
    if not os.path.exists(protocol_path):
        logger.warning("Protocol file not found: %s", protocol_path)
        return samples

    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            speaker_id = parts[0]
            audio_id = parts[1]
            attack_type = parts[3]
            label_str = parts[4]

            # Map label: bonafide=0, spoof=1
            label = 0 if label_str == "bonafide" else 1

            # Find audio file (try .flac first, then .wav)
            filepath = None
            for ext in [".flac", ".wav"]:
                candidate = os.path.join(audio_dir, f"{audio_id}{ext}")
                if os.path.exists(candidate):
                    filepath = candidate
                    break

            if filepath is None:
                continue

            samples.append({
                "filepath": filepath,
                "label": label,
                "speaker_id": speaker_id,
                "attack_type": attack_type if label == 1 else "bonafide",
                "dataset": "asvspoof2019",
            })

    return samples


def parse_asvspoof2021_protocol(
    protocol_path: str,
    audio_dir: str,
) -> List[Dict]:
    """Parse ASVspoof 2021 DF protocol file.

    Protocol format may vary; this handles the standard DF track format.

    Args:
        protocol_path: Path to the protocol file.
        audio_dir: Directory containing audio files.

    Returns:
        List of sample dicts.
    """
    samples = []
    if not os.path.exists(protocol_path):
        logger.warning("Protocol file not found: %s", protocol_path)
        return samples

    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            speaker_id = parts[0]
            audio_id = parts[1]
            attack_type = parts[3]
            label_str = parts[4]

            label = 0 if label_str == "bonafide" else 1

            filepath = None
            for ext in [".flac", ".wav"]:
                candidate = os.path.join(audio_dir, f"{audio_id}{ext}")
                if os.path.exists(candidate):
                    filepath = candidate
                    break

            if filepath is None:
                continue

            samples.append({
                "filepath": filepath,
                "label": label,
                "speaker_id": speaker_id,
                "attack_type": attack_type if label == 1 else "bonafide",
                "dataset": "asvspoof2021",
            })

    return samples


def parse_librispeech(audio_dir: str) -> List[Dict]:
    """Parse LibriSpeech directory for bonafide (real) speech.

    LibriSpeech is organized as: speaker_id/chapter_id/file.flac
    All LibriSpeech samples are bonafide (label=0).

    Args:
        audio_dir: Root directory of LibriSpeech subset.

    Returns:
        List of sample dicts (all label=0).
    """
    samples = []
    if not os.path.isdir(audio_dir):
        logger.warning("LibriSpeech directory not found: %s", audio_dir)
        return samples

    for speaker_dir in Path(audio_dir).iterdir():
        if not speaker_dir.is_dir():
            continue
        speaker_id = f"LS_{speaker_dir.name}"
        for chapter_dir in speaker_dir.iterdir():
            if not chapter_dir.is_dir():
                continue
            for audio_file in chapter_dir.glob("*.flac"):
                samples.append({
                    "filepath": str(audio_file),
                    "label": 0,
                    "speaker_id": speaker_id,
                    "attack_type": "bonafide",
                    "dataset": "librispeech",
                })

    return samples


def compute_duration(filepath: str) -> float:
    """Compute audio duration in seconds without loading the full file.

    Args:
        filepath: Path to audio file.

    Returns:
        Duration in seconds, or 0.0 on error.
    """
    try:
        import soundfile as sf
        info = sf.info(filepath)
        return info.duration
    except Exception:
        return 0.0


def create_speaker_disjoint_splits(
    samples: List[Dict],
    train_size: int = TRAIN_SIZE,
    val_size: int = VAL_SIZE,
    test_size: int = TEST_SIZE,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Create speaker-disjoint train/val/test splits.

    Ensures:
    - No speaker appears in multiple splits
    - 50/50 class balance in each split
    - Held-out TTS attack types in test set

    Args:
        samples: All parsed samples.
        train_size: Target training set size.
        val_size: Target validation set size.
        test_size: Target test set size.
        seed: Random seed.

    Returns:
        Tuple of (train_samples, val_samples, test_samples).
    """
    rng = np.random.RandomState(seed)

    # Group samples by speaker
    speaker_samples: Dict[str, List[Dict]] = defaultdict(list)
    for s in samples:
        speaker_samples[s["speaker_id"]].append(s)

    speakers = list(speaker_samples.keys())
    rng.shuffle(speakers)

    # Collect all attack types
    all_attack_types = set(s["attack_type"] for s in samples if s["label"] == 1)
    logger.info("Found %d unique attack types: %s", len(all_attack_types), all_attack_types)

    # Reserve some attack types for test-only (held-out)
    attack_list = sorted(all_attack_types)
    n_held_out = max(1, len(attack_list) // 4)  # Hold out ~25% of attack types
    held_out_attacks = set(attack_list[-n_held_out:])
    train_attacks = all_attack_types - held_out_attacks
    logger.info("Held-out test attack types: %s", held_out_attacks)
    logger.info("Training attack types: %s", train_attacks)

    # Assign speakers to splits
    # Strategy: allocate speakers proportionally, ensuring disjointness
    total_target = train_size + val_size + test_size
    train_ratio = train_size / total_target
    val_ratio = val_size / total_target

    train_speakers = []
    val_speakers = []
    test_speakers = []

    # Accumulate sample counts to hit targets
    train_count = 0
    val_count = 0

    for speaker in speakers:
        n = len(speaker_samples[speaker])
        if train_count < train_size * 1.2:  # Slight oversampling to allow balancing
            train_speakers.append(speaker)
            train_count += n
        elif val_count < val_size * 1.2:
            val_speakers.append(speaker)
            val_count += n
        else:
            test_speakers.append(speaker)

    # Collect samples per split
    train_samples = []
    val_samples = []
    test_samples = []

    for speaker in train_speakers:
        for s in speaker_samples[speaker]:
            # Exclude held-out attack types from training
            if s["label"] == 1 and s["attack_type"] in held_out_attacks:
                continue
            train_samples.append(s)

    for speaker in val_speakers:
        for s in speaker_samples[speaker]:
            if s["label"] == 1 and s["attack_type"] in held_out_attacks:
                continue
            val_samples.append(s)

    for speaker in test_speakers:
        test_samples.append(speaker_samples[speaker])

    # Flatten test samples
    test_flat = []
    for speaker in test_speakers:
        test_flat.extend(speaker_samples[speaker])
    test_samples = test_flat

    # Balance each split to 50/50
    train_samples = _balance_classes(train_samples, train_size, rng)
    val_samples = _balance_classes(val_samples, val_size, rng)
    test_samples = _balance_classes(test_samples, test_size, rng)

    return train_samples, val_samples, test_samples


def _balance_classes(
    samples: List[Dict],
    target_size: int,
    rng: np.random.RandomState,
) -> List[Dict]:
    """Balance samples to 50/50 class ratio and target size.

    Args:
        samples: Input samples.
        target_size: Target total count.
        rng: Random state.

    Returns:
        Balanced sample list.
    """
    real_samples = [s for s in samples if s["label"] == 0]
    fake_samples = [s for s in samples if s["label"] == 1]

    half = target_size // 2

    # Subsample or repeat to reach target
    if len(real_samples) >= half:
        indices = rng.choice(len(real_samples), size=half, replace=False)
        real_samples = [real_samples[i] for i in indices]
    else:
        # Repeat with replacement if not enough
        indices = rng.choice(len(real_samples), size=half, replace=True)
        real_samples = [real_samples[i] for i in indices]

    if len(fake_samples) >= half:
        indices = rng.choice(len(fake_samples), size=half, replace=False)
        fake_samples = [fake_samples[i] for i in indices]
    else:
        indices = rng.choice(len(fake_samples), size=half, replace=True)
        fake_samples = [fake_samples[i] for i in indices]

    balanced = real_samples + fake_samples
    rng.shuffle(balanced)
    return balanced


def verify_no_speaker_overlap(
    train: List[Dict], val: List[Dict], test: List[Dict]
) -> bool:
    """Verify zero speaker overlap between splits.

    Args:
        train: Training samples.
        val: Validation samples.
        test: Test samples.

    Returns:
        True if no overlap, False otherwise.
    """
    train_speakers = set(s["speaker_id"] for s in train)
    val_speakers = set(s["speaker_id"] for s in val)
    test_speakers = set(s["speaker_id"] for s in test)

    tv_overlap = train_speakers & val_speakers
    tt_overlap = train_speakers & test_speakers
    vt_overlap = val_speakers & test_speakers

    if tv_overlap or tt_overlap or vt_overlap:
        logger.error("Speaker overlap detected!")
        logger.error("  Train-Val overlap: %d speakers", len(tv_overlap))
        logger.error("  Train-Test overlap: %d speakers", len(tt_overlap))
        logger.error("  Val-Test overlap: %d speakers", len(vt_overlap))
        return False

    logger.info("✓ ZERO speaker overlap confirmed")
    return True


def print_summary(train: List[Dict], val: List[Dict], test: List[Dict]) -> None:
    """Print detailed split summary."""
    for name, split in [("Train", train), ("Val", val), ("Test", test)]:
        labels = Counter(s["label"] for s in split)
        datasets = Counter(s["dataset"] for s in split)
        attacks = Counter(s["attack_type"] for s in split)
        speakers = len(set(s["speaker_id"] for s in split))

        logger.info("─── %s Split ───", name)
        logger.info("  Total samples: %d", len(split))
        logger.info("  Real (0): %d | Fake (1): %d", labels.get(0, 0), labels.get(1, 0))
        logger.info("  Unique speakers: %d", speakers)
        logger.info("  Datasets: %s", dict(datasets))
        logger.info("  Attack types: %s", dict(attacks))


def main():
    """Main entry point for preprocessing."""
    parser = argparse.ArgumentParser(description="Build dataset manifests")
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/raw",
        help="Root directory containing raw datasets",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/splits",
        help="Directory to save manifest JSON files",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    data_root = args.data_root
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # ── Parse all datasets ───────────────────────────────────────────────
    all_samples = []

    # ASVspoof 2019 LA
    asvspoof2019_root = os.path.join(data_root, "asvspoof2019", "LA")
    for subset in ["ASVspoof2019_LA_train", "ASVspoof2019_LA_dev", "ASVspoof2019_LA_eval"]:
        protocol_name = f"ASVspoof2019.LA.cm.{subset.split('_')[-1]}.trl.txt"
        protocol_path = os.path.join(
            asvspoof2019_root, "ASVspoof2019_LA_cm_protocols", protocol_name
        )
        audio_dir = os.path.join(asvspoof2019_root, subset, "flac")
        samples = parse_asvspoof2019_protocol(protocol_path, audio_dir)
        all_samples.extend(samples)
        logger.info("ASVspoof 2019 %s: %d samples", subset, len(samples))

    # ASVspoof 2021 DF
    asvspoof2021_root = os.path.join(data_root, "asvspoof2021")
    if os.path.isdir(asvspoof2021_root):
        protocol_path = os.path.join(asvspoof2021_root, "keys", "DF", "CM", "trial_metadata.txt")
        audio_dir = os.path.join(asvspoof2021_root, "ASVspoof2021_DF_eval", "flac")
        samples = parse_asvspoof2021_protocol(protocol_path, audio_dir)
        all_samples.extend(samples)
        logger.info("ASVspoof 2021 DF: %d samples", len(samples))

    # LibriSpeech
    librispeech_root = os.path.join(data_root, "librispeech", "train-clean-100")
    # Also check for Kaggle-style paths
    if not os.path.isdir(librispeech_root):
        librispeech_root = os.path.join(data_root, "LibriSpeech", "train-clean-100")
    samples = parse_librispeech(librispeech_root)
    all_samples.extend(samples)
    logger.info("LibriSpeech: %d samples", len(samples))

    logger.info("Total samples parsed: %d", len(all_samples))

    if len(all_samples) == 0:
        logger.error(
            "No samples found! Ensure datasets are in %s. "
            "See download_datasets.sh for data acquisition.",
            data_root,
        )
        return

    # ── Create splits ────────────────────────────────────────────────────
    train, val, test = create_speaker_disjoint_splits(
        all_samples, seed=args.seed
    )

    # ── Verify no speaker overlap ────────────────────────────────────────
    verify_no_speaker_overlap(train, val, test)

    # ── Print summary ────────────────────────────────────────────────────
    print_summary(train, val, test)

    # ── Save manifests ───────────────────────────────────────────────────
    for name, split in [("train", train), ("val", val), ("test", test)]:
        manifest_path = os.path.join(output_dir, f"{name}_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(split, f, indent=2)
        logger.info("Saved %s manifest: %s (%d samples)", name, manifest_path, len(split))

    logger.info("All manifests saved to %s", output_dir)


if __name__ == "__main__":
    main()

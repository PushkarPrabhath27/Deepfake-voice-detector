"""
Master Training Script — Full Pipeline Orchestration
======================================================
End-to-end training pipeline: loads config, builds dataset,
initializes model, and runs training with all components.

Author: Pushkal
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def setup_logging(output_dir: str):
    """Configure logging to both console and file."""
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "training.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path),
        ],
    )


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    """Main entry point for training."""
    parser = argparse.ArgumentParser(description="Train DeepFake Voice Detector")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training config YAML",
    )
    parser.add_argument("--data-root", type=str, default="data", help="Data root directory")
    parser.add_argument("--output-dir", type=str, default="checkpoints", help="Output directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config) if os.path.exists(args.config) else {}
    if args.epochs:
        config["epochs"] = args.epochs
    config["batch_size"] = args.batch_size

    setup_logging(args.output_dir)
    logger.info("=" * 60)
    logger.info("DeepFake Voice Detection — Training Pipeline")
    logger.info("=" * 60)
    logger.info("Config: %s", json.dumps(config, indent=2, default=str))

    # ── Import components (deferred for deployment flexibility) ───────
    import torch
    from torch.utils.data import DataLoader

    from src.models.full_model import DeepFakeDetector
    from src.training.loss_functions import MultiTaskLoss
    from src.training.trainer import Trainer
    from src.training.dataset import DeepFakeVoiceDataset, get_balanced_sampler, collate_fn

    # ── Dataset ──────────────────────────────────────────────────────────
    train_manifest = os.path.join(args.data_root, "splits", "train_manifest.json")
    val_manifest = os.path.join(args.data_root, "splits", "val_manifest.json")

    if not os.path.exists(train_manifest):
        logger.warning("Train manifest not found at %s. Run preprocess_all.py first.", train_manifest)
        logger.info("For Kaggle: use the notebook pipeline to generate manifests.")
        return

    train_dataset = DeepFakeVoiceDataset(
        manifest_path=train_manifest,
        is_training=True,
    )
    val_dataset = DeepFakeVoiceDataset(
        manifest_path=val_manifest,
        is_training=False,
    )

    sampler = get_balanced_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    logger.info("Train: %d samples | Val: %d samples", len(train_dataset), len(val_dataset))

    # ── Model ────────────────────────────────────────────────────────────
    model = DeepFakeDetector(
        d_model=config.get("d_model", 256),
        nhead=config.get("nhead", 8),
        num_layers=config.get("num_layers", 4),
        dim_feedforward=config.get("dim_feedforward", 1024),
        dropout=config.get("dropout", 0.1),
    )

    params = model.count_parameters()
    logger.info("Model parameters: %s", json.dumps(params, indent=2))

    # ── Loss ─────────────────────────────────────────────────────────────
    criterion = MultiTaskLoss(
        label_smoothing=config.get("label_smoothing", 0.1),
    )

    # ── Trainer ──────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        config=config,
        output_dir=args.output_dir,
        device=args.device,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    # ── Train ────────────────────────────────────────────────────────────
    history = trainer.train()

    logger.info("Training complete. Best EER: %.4f", history["best_eer"])
    logger.info("Checkpoints saved to %s", args.output_dir)

    # Save history
    history_path = os.path.join(args.output_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()

"""
Trainer — Production-Grade Training Loop
==========================================
Complete training with:
  - AdamW + cosine annealing with linear warmup
  - Gradient accumulation, gradient clipping
  - SpecAugment data augmentation
  - Mixed precision (AMP)
  - TensorBoard + W&B logging
  - Early stopping on validation EER
  - Checkpoint save/resume

Author: Pushkal
"""

import gc
import logging
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class SpecAugment:
    """SpecAugment: frequency and time masking for spectrograms.

    Applied independently to each spectrogram view during training.

    Args:
        freq_mask_param: Maximum frequency mask width. Default 15.
        time_mask_param: Maximum time mask width. Default 35.
        n_freq_masks: Number of frequency masks. Default 2.
        n_time_masks: Number of time masks. Default 2.
        mask_value: Value to fill masked regions. Default 0.0.
    """

    def __init__(
        self,
        freq_mask_param: int = 15,
        time_mask_param: int = 35,
        n_freq_masks: int = 2,
        n_time_masks: int = 2,
        mask_value: float = 0.0,
    ):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks
        self.mask_value = mask_value

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        """Apply SpecAugment to a batch of spectrograms.

        Args:
            spec: Spectrogram tensor [B, C, F, T].

        Returns:
            Augmented spectrogram [B, C, F, T].
        """
        spec = spec.clone()
        B, C, F, T = spec.shape

        for b in range(B):
            # Frequency masks
            for _ in range(self.n_freq_masks):
                f = int(torch.randint(0, self.freq_mask_param + 1, (1,)).item())
                f = min(f, F)
                f0 = int(torch.randint(0, max(1, F - f), (1,)).item())
                spec[b, :, f0 : f0 + f, :] = self.mask_value

            # Time masks
            for _ in range(self.n_time_masks):
                t = int(torch.randint(0, self.time_mask_param + 1, (1,)).item())
                t = min(t, T)
                t0 = int(torch.randint(0, max(1, T - t), (1,)).item())
                spec[b, :, :, t0 : t0 + t] = self.mask_value

        return spec


class Trainer:
    """Production-grade training loop for DeepFakeDetector.

    Args:
        model: DeepFakeDetector model.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        criterion: MultiTaskLoss instance.
        config: Training configuration dict.
        output_dir: Directory for checkpoints and logs.
        device: CUDA device. Default 'cuda'.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        config: Dict,
        output_dir: str = "checkpoints",
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.config = config
        self.output_dir = output_dir
        self.device = device

        os.makedirs(output_dir, exist_ok=True)

        # ── Optimizer ────────────────────────────────────────────────────
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.get("lr", 1e-4),
            weight_decay=config.get("weight_decay", 1e-5),
            betas=config.get("betas", (0.9, 0.999)),
        )

        # ── Scheduler: cosine with linear warmup ─────────────────────────
        self.warmup_epochs = config.get("warmup_epochs", 5)
        self.total_epochs = config.get("epochs", 50)
        self.lr_start = config.get("lr_min", 1e-6)
        self.lr_peak = config.get("lr", 1e-4)
        self.lr_end = config.get("lr_min", 1e-6)

        self.scheduler = LambdaLR(
            self.optimizer, lr_lambda=self._cosine_warmup_lambda
        )

        # ── AMP ──────────────────────────────────────────────────────────
        self.scaler = GradScaler()
        self.use_amp = config.get("use_amp", True) and device != "cpu"

        # ── Gradient accumulation ────────────────────────────────────────
        self.grad_accum_steps = config.get("grad_accum_steps", 4)
        self.max_grad_norm = config.get("max_grad_norm", 1.0)

        # ── SpecAugment ──────────────────────────────────────────────────
        self.spec_augment = SpecAugment(
            freq_mask_param=config.get("freq_mask_param", 15),
            time_mask_param=config.get("time_mask_param", 35),
            n_freq_masks=config.get("n_freq_masks", 2),
            n_time_masks=config.get("n_time_masks", 2),
        )

        # ── Early stopping ───────────────────────────────────────────────
        self.patience = config.get("patience", 10)
        self.best_val_eer = float("inf")
        self.patience_counter = 0

        # ── State ────────────────────────────────────────────────────────
        self.current_epoch = 0
        self.global_step = 0

        # ── Optional loggers ─────────────────────────────────────────────
        self.wandb_run = None
        self.tb_writer = None

    def _cosine_warmup_lambda(self, epoch: int) -> float:
        """Compute learning rate multiplier for cosine warmup schedule."""
        if epoch < self.warmup_epochs:
            # Linear warmup
            return (self.lr_start + (self.lr_peak - self.lr_start) * epoch / self.warmup_epochs) / self.lr_peak
        else:
            # Cosine decay
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return max(self.lr_end / self.lr_peak, cosine_decay)

    def train(self, num_epochs: Optional[int] = None) -> Dict:
        """Run full training loop.

        Args:
            num_epochs: Override total epochs. Default from config.

        Returns:
            Dict with training history ('train_losses', 'val_eers', 'best_eer').
        """
        epochs = num_epochs or self.total_epochs
        history = {"train_losses": [], "val_eers": [], "best_eer": float("inf")}

        logger.info("Starting training for %d epochs", epochs)
        logger.info("Model parameters: %s", self.model.count_parameters() if hasattr(self.model, 'count_parameters') else 'N/A')

        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch

            # ── Train one epoch ──────────────────────────────────────────
            train_loss = self._train_epoch()
            history["train_losses"].append(train_loss)

            # ── Validate ─────────────────────────────────────────────────
            val_metrics = self._validate_epoch()
            val_eer = val_metrics.get("eer", 1.0)
            history["val_eers"].append(val_eer)

            # ── Scheduler step ───────────────────────────────────────────
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]

            # ── Logging ──────────────────────────────────────────────────
            logger.info(
                "Epoch %d/%d — Train Loss: %.4f | Val EER: %.4f | LR: %.2e",
                epoch + 1, epochs, train_loss, val_eer, current_lr,
            )

            if self.wandb_run:
                try:
                    import wandb
                    wandb.log({
                        "epoch": epoch + 1,
                        "train/total_loss": train_loss,
                        "val/eer": val_eer,
                        "lr": current_lr,
                        **{f"val/{k}": v for k, v in val_metrics.items()},
                    }, step=self.global_step)
                except ImportError:
                    pass

            # ── Checkpoint ───────────────────────────────────────────────
            self._save_checkpoint(epoch, val_eer)

            if val_eer < self.best_val_eer:
                self.best_val_eer = val_eer
                history["best_eer"] = val_eer
                self._save_checkpoint(epoch, val_eer, is_best=True)
                self.patience_counter = 0
                logger.info("  ★ New best EER: %.4f", val_eer)
            else:
                self.patience_counter += 1

            # ── Early stopping ───────────────────────────────────────────
            if self.patience_counter >= self.patience:
                logger.info("Early stopping triggered after %d epochs", epoch + 1)
                break

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return history

    def _train_epoch(self) -> float:
        """Train for one epoch.

        Returns:
            Average training loss.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(self.train_loader):
            if batch["mel"].size(0) == 0:
                continue

            # Move to device
            mel = batch["mel"].to(self.device)
            cqt = batch["cqt"].to(self.device)
            phase = batch["phase"].to(self.device)
            labels = batch["label"].to(self.device)
            codec_labels = batch["codec_label"].to(self.device)

            # Apply SpecAugment
            mel = self.spec_augment(mel)
            cqt = self.spec_augment(cqt)
            phase = self.spec_augment(phase)

            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    outputs = self.model.forward_train(mel, cqt, phase)
                    losses = self.criterion(outputs, labels, codec_labels)
                    loss = losses["total"] / self.grad_accum_steps

                self.scaler.scale(loss).backward()
            else:
                outputs = self.model.forward_train(mel, cqt, phase)
                losses = self.criterion(outputs, labels, codec_labels)
                loss = losses["total"] / self.grad_accum_steps
                loss.backward()

            # Gradient accumulation step
            if (batch_idx + 1) % self.grad_accum_steps == 0:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.global_step += 1

            total_loss += losses["total"].item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def _validate_epoch(self) -> Dict[str, float]:
        """Validate current model.

        Returns:
            Dict with 'eer', 'auc', and per-component metrics.
        """
        self.model.eval()
        all_scores = []
        all_labels = []

        for batch in self.val_loader:
            if batch["mel"].size(0) == 0:
                continue

            mel = batch["mel"].to(self.device)
            cqt = batch["cqt"].to(self.device)
            phase = batch["phase"].to(self.device)
            labels = batch["label"]

            outputs = self.model.forward_train(mel, cqt, phase)

            # Average branch probabilities for validation
            prob_mel = torch.sigmoid(outputs["logit_mel"]).cpu()
            prob_cqt = torch.sigmoid(outputs["logit_cqt"]).cpu()
            prob_phase = torch.sigmoid(outputs["logit_phase"]).cpu()
            avg_prob = (prob_mel + prob_cqt + prob_phase) / 3.0

            all_scores.append(avg_prob.squeeze(-1).numpy())
            all_labels.append(labels.numpy())

        if not all_scores:
            return {"eer": 1.0, "auc": 0.0}

        scores = np.concatenate(all_scores)
        labels = np.concatenate(all_labels)

        # Compute EER
        eer = self._compute_eer_simple(scores, labels)

        # Compute AUC
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(labels, scores)
        except Exception:
            auc = 0.0

        return {"eer": eer, "auc": auc}

    @staticmethod
    def _compute_eer_simple(scores: np.ndarray, labels: np.ndarray) -> float:
        """Simple EER computation.

        Args:
            scores: Predicted spoof probabilities.
            labels: Ground truth labels.

        Returns:
            Equal Error Rate.
        """
        try:
            from sklearn.metrics import roc_curve
            fpr, tpr, _ = roc_curve(labels, scores)
            fnr = 1.0 - tpr
            # Find the point where FPR ≈ FNR
            idx = np.nanargmin(np.abs(fpr - fnr))
            eer = (fpr[idx] + fnr[idx]) / 2.0
            return float(eer)
        except Exception:
            return 1.0

    def _save_checkpoint(
        self, epoch: int, val_eer: float, is_best: bool = False
    ) -> None:
        """Save model checkpoint.

        Args:
            epoch: Current epoch number.
            val_eer: Current validation EER.
            is_best: If True, save as 'best_model.pt'.
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_eer": self.best_val_eer,
            "config": self.config,
            "scaler_state_dict": self.scaler.state_dict() if self.use_amp else None,
            "global_step": self.global_step,
        }

        # Save latest checkpoint
        path = os.path.join(self.output_dir, f"checkpoint_epoch_{epoch + 1}.pt")
        torch.save(checkpoint, path)

        if is_best:
            best_path = os.path.join(self.output_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            logger.info("  Saved best model to %s (EER=%.4f)", best_path, val_eer)

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Resume training from a checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint["epoch"] + 1
        self.best_val_eer = checkpoint.get("best_val_eer", float("inf"))
        self.global_step = checkpoint.get("global_step", 0)

        if self.use_amp and checkpoint.get("scaler_state_dict"):
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        logger.info(
            "Resumed from epoch %d (best EER: %.4f)",
            self.current_epoch, self.best_val_eer,
        )

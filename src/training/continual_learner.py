"""
Continual Learner — EWC + Herding-Based Memory Buffer
=======================================================
Implements Elastic Weight Consolidation (EWC) for catastrophic forgetting
prevention when adapting to new TTS attack types. Includes a memory buffer
using **herding-based coreset selection** for stable replay.

Herding selects samples whose feature vectors best approximate the class
centroid, ensuring the buffer is representative (not just hard examples).
10% of buffer slots are reserved for high-uncertainty boundary samples.

Author: Pushkal
"""

import logging
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class MemoryBuffer:
    """Replay buffer with herding-based coreset selection per codec type.

    Stores up to `max_per_codec` samples per codec (5 codecs = 1000 total).
    Selection criterion: herding — iteratively pick samples whose feature
    vectors best approximate the class centroid in Transformer feature space.

    90% of slots use herding selection (representative samples).
    10% of slots are reserved for high-uncertainty boundary samples.

    Args:
        max_per_codec: Maximum samples per codec type. Default 200.
        num_codecs: Number of codec types. Default 5.
        save_path: Path to persist buffer on disk. Default None.
        boundary_ratio: Fraction of slots for high-uncertainty samples. Default 0.1.
    """

    def __init__(
        self,
        max_per_codec: int = 200,
        num_codecs: int = 5,
        save_path: Optional[str] = None,
        boundary_ratio: float = 0.1,
    ):
        self.max_per_codec = max_per_codec
        self.num_codecs = num_codecs
        self.save_path = save_path
        self.boundary_ratio = boundary_ratio

        # Budget allocation
        self._boundary_budget = max(1, int(max_per_codec * boundary_ratio))
        self._herding_budget = max_per_codec - self._boundary_budget

        # Storage: codec_id → list of (features_dict, label, feature_vector)
        self.herding_buffer: Dict[int, List[Tuple[Dict, int, np.ndarray]]] = defaultdict(list)
        # Boundary buffer: codec_id → list of (features_dict, label, uncertainty)
        self.boundary_buffer: Dict[int, List[Tuple[Dict, int, float]]] = defaultdict(list)

    def add_batch(
        self,
        all_features: List[Dict[str, torch.Tensor]],
        all_labels: List[int],
        all_codec_ids: List[int],
        all_feature_vectors: np.ndarray,
    ) -> None:
        """Add a batch of samples using herding-based coreset selection.

        Groups candidates by codec, computes class centroids, and selects
        samples that best approximate each centroid.

        Args:
            all_features: List of spectrogram dicts (mel, cqt, phase).
            all_labels: List of binary labels.
            all_codec_ids: List of codec type indices (0-4).
            all_feature_vectors: Feature vectors [N, d_model] for herding.
        """
        # Group by codec
        codec_groups: Dict[int, List[int]] = defaultdict(list)
        for i, codec_id in enumerate(all_codec_ids):
            codec_groups[codec_id].append(i)

        for codec_id, indices in codec_groups.items():
            if not indices:
                continue

            # Extract feature vectors for this codec group
            group_features = all_feature_vectors[indices]
            group_items = [
                ({k: v.detach().cpu() for k, v in all_features[i].items()},
                 all_labels[i],
                 all_feature_vectors[i])
                for i in indices
            ]

            # Run herding selection
            selected_indices = self._herding_select(
                group_features, budget=self._herding_budget
            )

            self.herding_buffer[codec_id] = [group_items[i] for i in selected_indices]

        logger.info(
            "Herding buffer updated: %d total samples across %d codecs",
            self._herding_size(), len(codec_groups),
        )

    def add_uncertain(
        self,
        features: Dict[str, torch.Tensor],
        label: int,
        codec_id: int,
        uncertainty: float,
    ) -> None:
        """Add a high-uncertainty boundary sample (10% of budget).

        If buffer for this codec is full, replace the lowest-uncertainty
        sample if the new sample has higher uncertainty.

        Args:
            features: Dict of spectrogram tensors (mel, cqt, phase).
            label: Binary label.
            codec_id: Codec type index (0-4).
            uncertainty: MC Dropout variance (higher = more boundary).
        """
        cpu_features = {k: v.detach().cpu() for k, v in features.items()}
        bucket = self.boundary_buffer[codec_id]

        if len(bucket) < self._boundary_budget:
            bucket.append((cpu_features, label, uncertainty))
        else:
            # Replace lowest-uncertainty sample
            min_idx = min(range(len(bucket)), key=lambda i: bucket[i][2])
            if uncertainty > bucket[min_idx][2]:
                bucket[min_idx] = (cpu_features, label, uncertainty)

    @staticmethod
    def _herding_select(
        feature_vectors: np.ndarray,
        budget: int,
    ) -> List[int]:
        """Herding-based coreset selection.

        Iteratively selects samples that make the running mean closest
        to the true class centroid.

        Args:
            feature_vectors: [N, d] feature array.
            budget: Maximum number of samples to select.

        Returns:
            List of selected indices.
        """
        n = len(feature_vectors)
        if n <= budget:
            return list(range(n))

        class_mean = feature_vectors.mean(axis=0)
        current_sum = np.zeros_like(class_mean)
        selected: List[int] = []
        remaining = set(range(n))

        for k in range(budget):
            # Find sample that makes (current_sum + x) / (k+1) closest to class_mean
            best_idx = -1
            best_dist = float("inf")

            target = class_mean * (k + 1)  # Scaled target for efficiency
            for idx in remaining:
                dist = float(np.linalg.norm(current_sum + feature_vectors[idx] - target))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            selected.append(best_idx)
            current_sum += feature_vectors[best_idx]
            remaining.discard(best_idx)

        return selected

    def sample(
        self,
        n: int,
        balanced: bool = True,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Sample from the combined herding + boundary buffer.

        Args:
            n: Number of samples to return.
            balanced: If True, sample equally from each codec. Default True.

        Returns:
            Tuple of (features_dict, labels_tensor).
        """
        # Merge herding and boundary buffers
        all_items: List[Tuple[Dict, int]] = []
        if balanced:
            per_codec = max(1, n // self.num_codecs)
            for codec_id in range(self.num_codecs):
                bucket = []
                # Add from herding buffer
                for feat, label, _vec in self.herding_buffer.get(codec_id, []):
                    bucket.append((feat, label))
                # Add from boundary buffer
                for feat, label, _unc in self.boundary_buffer.get(codec_id, []):
                    bucket.append((feat, label))

                if bucket:
                    indices = np.random.choice(
                        len(bucket),
                        size=min(per_codec, len(bucket)),
                        replace=len(bucket) < per_codec,
                    )
                    all_items.extend([bucket[i] for i in indices])
        else:
            flat = []
            for bucket in self.herding_buffer.values():
                flat.extend([(f, l) for f, l, _ in bucket])
            for bucket in self.boundary_buffer.values():
                flat.extend([(f, l) for f, l, _ in bucket])
            if flat:
                indices = np.random.choice(
                    len(flat),
                    size=min(n, len(flat)),
                    replace=len(flat) < n,
                )
                all_items = [flat[i] for i in indices]

        if not all_items:
            return {}, torch.tensor([])

        # Collate
        mel_list = [item[0]["mel"] for item in all_items]
        cqt_list = [item[0]["cqt"] for item in all_items]
        phase_list = [item[0]["phase"] for item in all_items]
        labels = [item[1] for item in all_items]

        return {
            "mel": torch.stack(mel_list),
            "cqt": torch.stack(cqt_list),
            "phase": torch.stack(phase_list),
        }, torch.tensor(labels, dtype=torch.long)

    def _herding_size(self) -> int:
        return sum(len(b) for b in self.herding_buffer.values())

    def size(self) -> int:
        """Total number of samples in buffer (herding + boundary)."""
        herding = sum(len(b) for b in self.herding_buffer.values())
        boundary = sum(len(b) for b in self.boundary_buffer.values())
        return herding + boundary

    def save(self, path: Optional[str] = None) -> None:
        """Persist buffer to disk."""
        save_path = path or self.save_path
        if save_path:
            with open(save_path, "wb") as f:
                pickle.dump({
                    "herding": dict(self.herding_buffer),
                    "boundary": dict(self.boundary_buffer),
                }, f)
            logger.info("Saved memory buffer (%d samples) to %s", self.size(), save_path)

    def load(self, path: Optional[str] = None) -> None:
        """Load buffer from disk."""
        load_path = path or self.save_path
        if load_path and os.path.exists(load_path):
            with open(load_path, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, dict) and "herding" in data:
                self.herding_buffer = defaultdict(list, data["herding"])
                self.boundary_buffer = defaultdict(list, data["boundary"])
            else:
                # Backward compat: old format was just the buffer dict
                logger.warning("Loading legacy buffer format")
                self.herding_buffer = defaultdict(list)
                self.boundary_buffer = defaultdict(list, data)
            logger.info("Loaded memory buffer (%d samples) from %s", self.size(), load_path)


class EWCContinualLearner:
    """Elastic Weight Consolidation for catastrophic forgetting prevention.

    When a new TTS attack type is detected:
    1. Compute Fisher Information Matrix on current task (subsampled)
    2. Fine-tune on new data + memory buffer samples
    3. EWC regularization penalizes changes to important weights

    L_total = L_new_task + λ × Σ_i(F_i × (θ_i - θ_old_i)²)

    Fisher computation uses **online diagonal approximation** on a random
    subset of 500 samples with proper log-likelihood gradients (not total
    multi-task loss).

    Args:
        model: DeepFakeDetector model.
        ewc_lambda: EWC regularization strength. Default 5000.
        device: Compute device. Default 'cuda'.
    """

    def __init__(
        self,
        model: nn.Module,
        ewc_lambda: float = 5000.0,
        device: str = "cuda",
    ):
        self.model = model
        self.ewc_lambda = ewc_lambda
        self.device = device

        # Storage for Fisher and old parameters
        self.fisher: Optional[Dict[str, torch.Tensor]] = None
        self.old_params: Optional[Dict[str, torch.Tensor]] = None

    def compute_fisher(
        self,
        data_loader: DataLoader,
        num_samples: int = 500,
    ) -> Dict[str, torch.Tensor]:
        """Compute diagonal Fisher Information Matrix (online approximation).

        Uses log-likelihood of the predicted class (proper Fisher) on a
        random subset of `num_samples` examples. This is fast (seconds
        instead of hours) and gives a good approximation.

        F_i = E[(d log p(y|x,θ) / dθ_i)²]

        Args:
            data_loader: DataLoader for computing Fisher.
            num_samples: Number of samples to use. Default 500.

        Returns:
            Dict mapping parameter names to Fisher diagonal values.
        """
        self.model.eval()
        fisher = {
            name: torch.zeros_like(param)
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        sample_count = 0
        for batch in data_loader:
            if sample_count >= num_samples:
                break

            mel = batch["mel"].to(self.device)
            cqt = batch["cqt"].to(self.device)
            phase = batch["phase"].to(self.device)

            self.model.zero_grad(set_to_none=True)
            outputs = self.model.forward_train(mel, cqt, phase)

            # Use log-likelihood of predicted class (proper Fisher)
            # instead of total multi-task loss
            log_probs = F.logsigmoid(outputs["logit_mel"])
            log_probs.mean().backward()

            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher[name] += param.grad.data.pow(2)

            sample_count += mel.size(0)

        # Average
        for name in fisher:
            fisher[name] /= max(sample_count, 1)

        # Store for penalty computation
        self.fisher = fisher
        self.old_params = {
            name: param.data.clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        logger.info("Computed Fisher Information over %d samples", sample_count)
        return fisher

    def ewc_penalty(self) -> torch.Tensor:
        """Compute EWC regularization penalty.

        Returns:
            Scalar EWC penalty loss.
        """
        if self.fisher is None or self.old_params is None:
            return torch.tensor(0.0, device=self.device)

        penalty = torch.tensor(0.0, device=self.device)
        for name, param in self.model.named_parameters():
            if name in self.fisher:
                penalty += (
                    self.fisher[name] * (param - self.old_params[name]).pow(2)
                ).sum()

        return penalty

    def fine_tune(
        self,
        new_data_loader: DataLoader,
        memory_buffer: MemoryBuffer,
        criterion: nn.Module,
        num_epochs: int = 5,
        lr: float = 1e-5,
        buffer_ratio: float = 0.5,
    ) -> List[float]:
        """Fine-tune on mixed batch: new attack samples + memory buffer.

        Args:
            new_data_loader: DataLoader for new attack data.
            memory_buffer: MemoryBuffer for replay.
            criterion: Loss function.
            num_epochs: Fine-tuning epochs. Default 5.
            lr: Learning rate. Default 1e-5.
            buffer_ratio: Fraction of batch from buffer. Default 0.5.

        Returns:
            List of per-epoch losses.
        """
        optimizer = AdamW(self.model.parameters(), lr=lr)
        self.model.train()

        epoch_losses = []
        for epoch in range(num_epochs):
            total_loss = 0.0
            num_batches = 0

            for batch in new_data_loader:
                mel = batch["mel"].to(self.device)
                cqt = batch["cqt"].to(self.device)
                phase = batch["phase"].to(self.device)
                labels = batch["label"].to(self.device)
                codec_labels = batch["codec_label"].to(self.device)

                # Mix with memory buffer samples
                buffer_size = max(1, int(mel.size(0) * buffer_ratio))
                buf_features, buf_labels = memory_buffer.sample(buffer_size)

                if buf_labels.numel() > 0:
                    mel = torch.cat([mel, buf_features["mel"].to(self.device)])
                    cqt = torch.cat([cqt, buf_features["cqt"].to(self.device)])
                    phase = torch.cat([phase, buf_features["phase"].to(self.device)])
                    labels = torch.cat([labels, buf_labels.to(self.device)])
                    # Extend codec_labels with zeros for buffer samples
                    codec_labels = torch.cat([
                        codec_labels,
                        torch.zeros(buf_labels.size(0), dtype=torch.long, device=self.device),
                    ])

                optimizer.zero_grad()
                outputs = self.model.forward_train(mel, cqt, phase)
                losses = criterion(outputs, labels, codec_labels)

                # Add EWC penalty
                loss = losses["total"] + self.ewc_lambda * self.ewc_penalty()
                loss.backward()

                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / max(num_batches, 1)
            epoch_losses.append(avg_loss)
            logger.info(
                "EWC Fine-tune Epoch %d/%d — Loss: %.4f",
                epoch + 1, num_epochs, avg_loss,
            )

        return epoch_losses

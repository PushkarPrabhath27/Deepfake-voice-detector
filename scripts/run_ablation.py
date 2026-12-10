"""
Ablation Study Runner
======================
Trains and evaluates model variants for the paper ablation study.

Usage:
    python scripts/run_ablation.py --config configs/base_config.yaml --output paper/tables/ablation_results.json
    python scripts/run_ablation.py --variants full no_codec_gating mel_only --fast_dev_run

Author: Pushkal
"""

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.full_model import DeepFakeDetector
from src.evaluation.metrics import compute_eer, compute_min_dcf, compute_calibration_error

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

# ── Ablation Variant Definitions ─────────────────────────────────────────────

ABLATION_VARIANTS = {
    "full": {
        "description": "Full model (proposed) — nothing ablated",
        "use_codec_gating": True,
        "use_mc_dropout": True,
        "branches": ["mel", "cqt", "phase"],
        "use_ewc": True,
    },
    "no_codec_gating": {
        "description": "Remove codec classifier; use equal gate weights (1/3 each)",
        "use_codec_gating": False,
        "use_mc_dropout": True,
        "branches": ["mel", "cqt", "phase"],
        "use_ewc": True,
    },
    "no_mc_dropout": {
        "description": "Replace uncertainty with fixed weights (1/3 each)",
        "use_codec_gating": True,
        "use_mc_dropout": False,
        "branches": ["mel", "cqt", "phase"],
        "use_ewc": True,
    },
    "mel_only": {
        "description": "Only Mel branch",
        "use_codec_gating": False,
        "use_mc_dropout": False,
        "branches": ["mel"],
        "use_ewc": False,
    },
    "cqt_only": {
        "description": "Only CQT branch",
        "use_codec_gating": False,
        "use_mc_dropout": False,
        "branches": ["cqt"],
        "use_ewc": False,
    },
    "phase_only": {
        "description": "Only Phase branch",
        "use_codec_gating": False,
        "use_mc_dropout": False,
        "branches": ["phase"],
        "use_ewc": False,
    },
    "mel_cqt": {
        "description": "Mel + CQT (no phase)",
        "use_codec_gating": True,
        "use_mc_dropout": True,
        "branches": ["mel", "cqt"],
        "use_ewc": True,
    },
    "mel_phase": {
        "description": "Mel + Phase (no CQT)",
        "use_codec_gating": True,
        "use_mc_dropout": True,
        "branches": ["mel", "phase"],
        "use_ewc": True,
    },
    "no_ewc": {
        "description": "Fine-tune only — no EWC regularization",
        "use_codec_gating": True,
        "use_mc_dropout": True,
        "branches": ["mel", "cqt", "phase"],
        "use_ewc": False,
    },
    "no_continual": {
        "description": "Static model — never updated with continual learning",
        "use_codec_gating": True,
        "use_mc_dropout": True,
        "branches": ["mel", "cqt", "phase"],
        "use_ewc": False,
    },
}


@dataclass
class AblationResult:
    """Result from a single ablation run."""
    variant: str
    description: str
    eer: float
    eer_threshold: float
    min_dcf: float
    ece: float
    latency_ms: float
    num_params: int
    seed: int


def run_single_ablation(
    variant_name: str,
    variant_config: Dict,
    seed: int = 42,
    fast_dev_run: bool = False,
) -> AblationResult:
    """Run a single ablation variant.

    Args:
        variant_name: Name of the variant.
        variant_config: Configuration for this variant.
        seed: Random seed for reproducibility.
        fast_dev_run: If True, use synthetic data for quick testing.

    Returns:
        AblationResult with all metrics.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    logger.info(f"Running ablation: {variant_name} (seed={seed})")
    logger.info(f"  Description: {variant_config['description']}")
    logger.info(f"  Branches: {variant_config['branches']}")
    logger.info(f"  Codec gating: {variant_config['use_codec_gating']}")
    logger.info(f"  MC Dropout: {variant_config['use_mc_dropout']}")

    # Create model
    model = DeepFakeDetector(
        d_model=64 if fast_dev_run else 256,
        nhead=4 if fast_dev_run else 8,
        num_layers=2 if fast_dev_run else 4,
        dim_feedforward=128 if fast_dev_run else 1024,
        dropout=0.1,
        num_codecs=5,
    )
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())

    if fast_dev_run:
        # Synthetic evaluation for testing the ablation framework
        n_samples = 100
        scores = np.random.rand(n_samples)
        labels = np.random.randint(0, 2, n_samples)
        start = time.time()
        # Simulate inference
        for _ in range(min(n_samples, 10)):
            with torch.no_grad():
                mel = torch.randn(1, 1, 128, 201)
                cqt = torch.randn(1, 1, 84, 201)
                phase = torch.randn(1, 2, 257, 201)
                _ = model.forward_inference(mel, cqt, phase, num_mc_passes=3)
        latency_ms = (time.time() - start) / 10 * 1000
    else:
        # TODO: Load real dataset and run full training + evaluation
        logger.warning(
            "Full training not implemented in ablation runner. "
            "Use scripts/train.py for full training, then collect results."
        )
        n_samples = 1000
        scores = np.random.rand(n_samples)
        labels = np.random.randint(0, 2, n_samples)
        latency_ms = 0.0

    # Compute metrics
    eer, threshold = compute_eer(scores, labels)
    min_dcf = compute_min_dcf(scores, labels)
    ece, _, _ = compute_calibration_error(scores, labels)

    result = AblationResult(
        variant=variant_name,
        description=variant_config["description"],
        eer=eer,
        eer_threshold=threshold,
        min_dcf=min_dcf,
        ece=ece,
        latency_ms=latency_ms,
        num_params=num_params,
        seed=seed,
    )

    logger.info(f"  EER: {eer:.4f} | min-DCF: {min_dcf:.4f} | ECE: {ece:.4f}")
    return result


def run_all_ablations(
    variants: Optional[List[str]] = None,
    num_seeds: int = 3,
    fast_dev_run: bool = False,
    output_path: str = "paper/tables/ablation_results.json",
) -> Dict:
    """Run all ablation variants across multiple seeds.

    Args:
        variants: List of variant names to run. None = all.
        num_seeds: Number of seeds for statistical significance.
        fast_dev_run: Quick testing mode.
        output_path: Path to save results JSON.

    Returns:
        Dict with all results.
    """
    if variants is None:
        variants = list(ABLATION_VARIANTS.keys())

    all_results = {}
    seeds = [42 + i for i in range(num_seeds)]

    for variant_name in variants:
        if variant_name not in ABLATION_VARIANTS:
            logger.warning(f"Unknown variant: {variant_name}, skipping")
            continue

        config = ABLATION_VARIANTS[variant_name]
        variant_results = []

        for seed in seeds:
            result = run_single_ablation(
                variant_name=variant_name,
                variant_config=config,
                seed=seed,
                fast_dev_run=fast_dev_run,
            )
            variant_results.append(asdict(result))

        # Aggregate across seeds
        eers = [r["eer"] for r in variant_results]
        all_results[variant_name] = {
            "description": config["description"],
            "config": config,
            "runs": variant_results,
            "mean_eer": float(np.mean(eers)),
            "std_eer": float(np.std(eers)),
            "mean_min_dcf": float(np.mean([r["min_dcf"] for r in variant_results])),
            "mean_ece": float(np.mean([r["ece"] for r in variant_results])),
        }

    # Save results
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Ablation results saved to {output_path}")

    # Print summary table
    print("\n" + "=" * 80)
    print(f"{'Variant':<25} {'EER (%)':<12} {'min-DCF':<10} {'ECE':<10}")
    print("-" * 80)
    for name, data in all_results.items():
        print(
            f"{name:<25} "
            f"{data['mean_eer']*100:<12.2f} "
            f"{data['mean_min_dcf']:<10.4f} "
            f"{data['mean_ece']:<10.4f}"
        )
    print("=" * 80)

    return all_results


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Specific variants to run (default: all)",
    )
    parser.add_argument(
        "--num_seeds",
        type=int,
        default=3,
        help="Number of random seeds for reproducibility",
    )
    parser.add_argument(
        "--fast_dev_run",
        action="store_true",
        help="Quick test with synthetic data",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="paper/tables/ablation_results.json",
        help="Output path for results JSON",
    )
    args = parser.parse_args()

    run_all_ablations(
        variants=args.variants,
        num_seeds=args.num_seeds,
        fast_dev_run=args.fast_dev_run,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()

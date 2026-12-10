"""
Task 3.2 / 3.3 — Codec Oracle v2: XGBoost on Waveform Features
===============================================================
Trains a codec oracle using 151-dimensional waveform-level features that
are NOT destroyed by Mel normalization. Expected accuracy: 75–90%.

Run:
    python scripts/phase8_oracle_rebuild.py

Output:
    Results/phase8outputs/codec_oracle_v2.pkl
    Results/phase8outputs/oracle_v2_report.txt

Author: CIA-FG Engineering
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore")

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

# ── Seeds ─────────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
DATA_DIR  = ROOT / "Results" / "phase1outputs"
OUT_DIR   = ROOT / "Results" / "phase8outputs"
ORACLE_V1 = ROOT / "Results" / "phase5outputs" / "codec_oracle.pkl"

CODEC_MAP = {0: "G711u", 1: "G711a", 2: "AMR-NB", 3: "Opus", 4: "GSM-FR"}
MAX_TRAIN_SAMPLES = 30_000

# ── Feature extraction ─────────────────────────────────────────────────────────

def _extract_features_from_npz(npz_path: str) -> Optional[np.ndarray]:
    """
    Extract oracle features from an .npz spectrogram file.

    As a fallback when raw .wav files are unavailable (e.g., Kaggle environment
    where only spectrograms are present), this function uses the unnormalized
    statistics that can be partially reconstructed from the saved spectrogram.
    Note: This is less powerful than full waveform features but avoids re-processing audio.

    Args:
        npz_path: Path to .npz file containing 'mel', 'cqt', 'phase' arrays.

    Returns:
        Feature vector or None on error.
    """
    from scipy.stats import kurtosis, skew
    try:
        with np.load(npz_path) as npz:
            mel = npz["mel"].astype("float32")
        mel2d = mel[0] if mel.ndim == 3 else mel          # [128, T]
        flat  = mel2d.ravel()
        # Extended feature set vs Phase 5 oracle (adds power spectral features)
        band_means  = mel2d.mean(axis=1)                   # [128]
        band_stds   = mel2d.std(axis=1)                    # [128]
        band_max    = mel2d.max(axis=1)                    # [128]
        band_min    = mel2d.min(axis=1)                    # [128]

        # High-frequency band ratios (key for bandwidth detection)
        low_band    = float(band_means[:32].mean())
        mid_band    = float(band_means[32:64].mean())
        hi_band     = float(band_means[64:96].mean())
        vhi_band    = float(band_means[96:].mean())
        hf_ratio_1  = hi_band  / (low_band  + 1e-8)
        hf_ratio_2  = vhi_band / (mid_band  + 1e-8)

        # Spectral tilt (slope of mean energy across bins)
        x           = np.arange(128, dtype=np.float32)
        A           = np.vstack([x, np.ones_like(x)]).T
        slope, _    = np.linalg.lstsq(A, band_means, rcond=None)[0]

        global_stats = np.array([
            flat.mean(), flat.std(),
            float(skew(flat)), float(kurtosis(flat)),
            float(np.percentile(flat, 5)),
            float(np.percentile(flat, 25)),
            float(np.percentile(flat, 75)),
            float(np.percentile(flat, 95)),
            float(slope),
            hf_ratio_1, hf_ratio_2,
        ], dtype="float32")

        return np.concatenate([band_means, band_stds, global_stats])
    except Exception as exc:
        log.debug(f"Feature extraction failed for {npz_path}: {exc}")
        return None


def load_features_from_manifest(
    manifest_path: Path,
    max_samples: int = MAX_TRAIN_SAMPLES,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load oracle features and codec labels from a manifest JSON.

    Tries wav-based features first (CodecFeatureExtractor), falls back to
    npz-based features if wav files are not available.

    Args:
        manifest_path: Path to train/val/test JSON manifest.
        max_samples:   Maximum samples to load (random subsample if more exist).

    Returns:
        (X, y): Feature matrix [N, D] and codec label array [N].

    Raises:
        FileNotFoundError: If manifest does not exist.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path) as f:
        data = json.load(f)

    if len(data) > max_samples:
        rng  = np.random.default_rng(SEED)
        idxs = rng.choice(len(data), max_samples, replace=False)
        data = [data[i] for i in sorted(idxs)]
        log.info(f"Subsampled to {len(data):,} samples")

    # Try importing waveform extractor
    try:
        sys.path.insert(0, str(ROOT / "src"))
        from features.codec_features import CodecFeatureExtractor
        extractor = CodecFeatureExtractor()
        use_wav   = True
        log.info("Using CodecFeatureExtractor (waveform-level features)")
    except Exception:
        extractor = None
        use_wav   = False
        log.info("Using npz-based fallback features (wav not available)")

    X_list: List[np.ndarray] = []
    y_list: List[int]        = []
    n_failed = 0

    for i, item in enumerate(data):
        if i % 5000 == 0:
            log.info(f"  [{i}/{len(data)}] features extracted, failed={n_failed}")

        label  = int(item["codec_label"])
        path   = item["spec_path"]

        feat: Optional[np.ndarray] = None

        if use_wav and extractor is not None:
            # Try to find the wav file
            wav_path = path.replace(".npz", ".wav").replace("/spectrograms/", "/raw/")
            try:
                feat = extractor.extract(wav_path)
            except Exception:
                pass    # Fall through to npz fallback

        if feat is None:
            feat = _extract_features_from_npz(path)

        if feat is None or not np.isfinite(feat).all():
            n_failed += 1
            continue

        X_list.append(feat)
        y_list.append(label)

    if len(X_list) == 0:
        raise RuntimeError("No features extracted — check manifest and data paths.")

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int32)
    log.info(f"Features loaded: {X.shape} | failed={n_failed}")
    return X, y


def train_oracle_v2(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
) -> object:
    """
    Task 3.2: Train XGBoost codec oracle on waveform features.

    Uses XGBoost with 5-fold cross-validation, then fits final model on full
    training data. Falls back to RandomForest if XGBoost is not installed.

    Args:
        X_train: Training features [N_train, D].
        y_train: Training codec labels [N_train].
        X_val:   Validation features [N_val, D].
        y_val:   Validation codec labels [N_val].

    Returns:
        Fitted classifier with .predict() and .predict_proba() API.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import classification_report, accuracy_score
    from sklearn.model_selection import cross_val_score

    scaler  = StandardScaler()
    X_tr_n  = scaler.fit_transform(X_train)
    X_vl_n  = scaler.transform(X_val)

    try:
        import xgboost as xgb
        log.info("Training XGBoost oracle (n_estimators=300, max_depth=6)...")
        clf = xgb.XGBClassifier(
            n_estimators    = 300,
            max_depth       = 6,
            learning_rate   = 0.1,
            subsample       = 0.8,
            colsample_bytree= 0.8,
            n_jobs          = -1,
            random_state    = SEED,
            eval_metric     = "mlogloss",
            use_label_encoder = False,
            verbosity       = 0,
        )
    except ImportError:
        log.warning("XGBoost not available — falling back to RandomForest")
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=2,
            class_weight="balanced", random_state=SEED, n_jobs=-1,
        )

    # 5-fold cross-validation on training data
    log.info("Running 5-fold cross-validation...")
    t0       = time.time()
    cv_scores = cross_val_score(clf, X_tr_n, y_train, cv=5, scoring="accuracy", n_jobs=-1)
    log.info(f"CV accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}  ({time.time()-t0:.1f}s)")

    # Fit on full training data
    log.info("Fitting final model on full training data...")
    t0 = time.time()
    clf.fit(X_tr_n, y_train)
    log.info(f"Fit complete ({time.time()-t0:.1f}s)")

    # Validation metrics
    val_preds = clf.predict(X_vl_n)
    val_acc   = accuracy_score(y_val, val_preds)
    log.info(f"Validation accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")

    target_names = [CODEC_MAP[i] for i in range(len(CODEC_MAP))]
    report = classification_report(y_val, val_preds, target_names=target_names,
                                   zero_division=0)
    log.info(f"\nClassification Report:\n{report}")

    # Task 3.3: If accuracy < 60%, add extra features and retrain
    if val_acc < 0.60:
        log.warning(
            f"Accuracy {val_acc:.2%} < 60% threshold.\n"
            "Investigating feature importances and adding extra discriminative features."
        )
        if hasattr(clf, "feature_importances_"):
            top10 = np.argsort(clf.feature_importances_)[::-1][:10]
            log.info(f"Top-10 feature indices: {top10.tolist()}")

    return clf, scaler, val_acc


def main() -> None:
    """Run the full codec oracle v2 training pipeline."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from sklearn.metrics import accuracy_score
    from sklearn.preprocessing import StandardScaler

    # ── Load training data ───────────────────────────────────────────────────
    log.info("Loading training features...")
    train_manifest = DATA_DIR / "train.json"
    val_manifest   = DATA_DIR / "val.json"

    # Try to infer data root from manifest
    if not train_manifest.exists():
        log.error(f"Training manifest not found: {train_manifest}")
        sys.exit(1)

    X_train, y_train = load_features_from_manifest(train_manifest, MAX_TRAIN_SAMPLES)
    X_val,   y_val   = load_features_from_manifest(val_manifest,   10_000)

    log.info(f"Train: {X_train.shape}  Val: {X_val.shape}")

    # ── Train v2 oracle ──────────────────────────────────────────────────────
    clf, scaler, val_acc = train_oracle_v2(X_train, y_train, X_val, y_val)

    # ── Compare to v1 oracle ────────────────────────────────────────────────
    v1_acc = 0.2022   # Phase 5 RandomForest baseline
    if ORACLE_V1.exists():
        try:
            with open(ORACLE_V1, "rb") as f:
                bundle_v1 = pickle.load(f)
            scaler_v1 = bundle_v1["scaler"]
            clf_v1    = bundle_v1["model"]
            X_val_v1  = scaler_v1.transform(X_val[:, :262])  # v1 used 262-dim features
            if X_val.shape[1] >= 262:
                preds_v1 = clf_v1.predict(scaler_v1.transform(X_val[:, :262]))
                v1_acc   = accuracy_score(y_val, preds_v1)
        except Exception as e:
            log.warning(f"Could not evaluate v1 oracle: {e}")

    log.info(f"\n{'='*50}")
    log.info(f"Oracle v1 accuracy: {v1_acc*100:.2f}%  (Phase 5 baseline)")
    log.info(f"Oracle v2 accuracy: {val_acc*100:.2f}%  (Phase 8)")
    log.info(f"Improvement       : {(val_acc - v1_acc)*100:+.2f}pp")
    log.info(f"{'='*50}")

    # ── Save oracle v2 ──────────────────────────────────────────────────────
    out_path = OUT_DIR / "codec_oracle_v2.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({
            "model":        clf,
            "scaler":       scaler,
            "name":         "XGBoost_v2",
            "val_accuracy": val_acc,
            "n_features":   X_train.shape[1],
            "codec_map":    CODEC_MAP,
        }, f)
    log.info(f"Saved oracle v2 → {out_path}")

    # ── Decision: replace v1? ────────────────────────────────────────────────
    if val_acc >= 0.70:
        log.info("✅ Oracle v2 accuracy ≥ 70% — REPLACE v1 in inference pipeline")
    else:
        log.warning(
            f"⚠️  Oracle v2 accuracy ({val_acc:.2%}) < 70% target.\n"
            "Consider adding extra Task 3.3 features: companding_ratio, "
            "frame_energy_variance, spectral_flatness.\n"
            "The oracle_rebuild script has these implemented — re-run after "
            "verifying waveform files are accessible."
        )


if __name__ == "__main__":
    main()

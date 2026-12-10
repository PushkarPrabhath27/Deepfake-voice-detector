#!/bin/bash
# ============================================================================
# DeepFake Voice Detector — Dataset Download Script
# ============================================================================
# Downloads all required datasets for training and evaluation.
#
# NOTE: For Kaggle training, use Kaggle Datasets instead of this script.
#       Kaggle dataset slugs:
#         - awsaf49/asvspoof-2019-dataset         (ASVspoof 2019 LA)
#         - awsaf49/asvspoof-2021-dataset         (ASVspoof 2021 DF)
#         - openslr/librispeech-clean             (LibriSpeech)
#         - daisukelab/musan-noise                (MUSAN)
# ============================================================================

set -e  # Exit on error
set -u  # Exit on undefined variable

echo "========================================"
echo "DeepFake Voice Detector - Data Download"
echo "========================================"

DATA_DIR="data/raw"
mkdir -p "$DATA_DIR"

# ── ASVspoof 2019 LA ─────────────────────────────────────────────────────────
echo "[1/4] Downloading ASVspoof 2019 LA..."
ASVSPOOF_2019_URL="https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip"
ASVSPOOF_2019_DIR="$DATA_DIR/asvspoof2019"

if [ ! -d "$ASVSPOOF_2019_DIR" ]; then
    mkdir -p "$ASVSPOOF_2019_DIR"
    wget -q --show-progress -O "$ASVSPOOF_2019_DIR/LA.zip" "$ASVSPOOF_2019_URL"
    unzip -q "$ASVSPOOF_2019_DIR/LA.zip" -d "$ASVSPOOF_2019_DIR"
    rm "$ASVSPOOF_2019_DIR/LA.zip"
    echo "  ✓ ASVspoof 2019 LA downloaded"
else
    echo "  ✓ ASVspoof 2019 LA already exists, skipping"
fi

# ── ASVspoof 2021 DF ─────────────────────────────────────────────────────────
echo "[2/4] ASVspoof 2021 DF track..."
echo "  ⚠ ASVspoof 2021 requires registration at https://www.asvspoof.org/database"
echo "  After downloading, place files in: $DATA_DIR/asvspoof2021/"

# ── LibriSpeech Clean-100 ────────────────────────────────────────────────────
echo "[3/4] Downloading LibriSpeech train-clean-100..."
LIBRISPEECH_URL="https://www.openslr.org/resources/12/train-clean-100.tar.gz"
LIBRISPEECH_DIR="$DATA_DIR/librispeech"

if [ ! -d "$LIBRISPEECH_DIR/train-clean-100" ]; then
    mkdir -p "$LIBRISPEECH_DIR"
    wget -q --show-progress -O "$LIBRISPEECH_DIR/train-clean-100.tar.gz" "$LIBRISPEECH_URL"
    tar -xzf "$LIBRISPEECH_DIR/train-clean-100.tar.gz" -C "$LIBRISPEECH_DIR"
    rm "$LIBRISPEECH_DIR/train-clean-100.tar.gz"
    echo "  ✓ LibriSpeech train-clean-100 downloaded"
else
    echo "  ✓ LibriSpeech already exists, skipping"
fi

# ── MUSAN Noise Library ───────────────────────────────────────────────────────
echo "[4/4] Downloading MUSAN noise library..."
MUSAN_URL="https://www.openslr.org/resources/17/musan.tar.gz"
MUSAN_DIR="$DATA_DIR/musan"

if [ ! -d "$MUSAN_DIR" ]; then
    mkdir -p "$MUSAN_DIR"
    wget -q --show-progress -O "$MUSAN_DIR/musan.tar.gz" "$MUSAN_URL"
    tar -xzf "$MUSAN_DIR/musan.tar.gz" -C "$MUSAN_DIR"
    rm "$MUSAN_DIR/musan.tar.gz"
    echo "  ✓ MUSAN noise library downloaded"
else
    echo "  ✓ MUSAN already exists, skipping"
fi

echo ""
echo "========================================"
echo "All downloads complete."
echo "Next step: python scripts/preprocess_all.py"
echo "========================================"

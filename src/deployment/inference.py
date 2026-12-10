"""
CIA-FG DeepFake Voice Detector — Inference Engine (Phase 11)
============================================================
Phase 11 upgrade: Switched from the fragile Spectrogram/Codec Oracle
pipeline to a robust, single-pass Wav2Vec2 model that inherently 
generalizes across all codecs and synthetic attacks.

Usage:
    engine = DeepFakeInference(
        model_path='Results/phase11outputs/w2v_best.pt',
    )
    result = engine.predict('audio/sample.wav')
"""

import time
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torchaudio
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor

from src.models.wav2vec_model import W2VDeepfakeDetector

logger = logging.getLogger(__name__)

TARGET_SR = 16000
MIN_SAMPLES = 64000  # Minimum 4.0 seconds as seen in training

class DeepFakeInference:
    """
    CIA-FG DeepFake Voice Detection Engine — Phase 11 Wav2Vec2 build.
    """
    def __init__(
        self,
        model_path: str,
        device: str = 'auto',
        threshold: float = 0.5,
    ):
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        ) if device == 'auto' else torch.device(device)

        logger.info(f'Loading Wav2Vec2 detector on {self.device}...')
        self.model = W2VDeepfakeDetector().to(self.device)
        
        # Load weights
        ck = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck)
        self.model.eval()
        n = sum(p.numel() for p in self.model.parameters())
        logger.info(f'Detector loaded: {n:,} params (frozen encoder + trainable MLP)')

        # Fast normalizer
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")
        self.threshold = threshold
        self.mode = 'Phase11_Wav2Vec2_SinglePass'

    def predict(self, audio_path: str) -> Dict[str, Any]:
        """Predict whether an audio file contains a deepfake voice."""
        t0 = time.perf_counter()

        # 1. Load & Resample Audio (Robust Fallback for Windows .flac)
        try:
            try:
                wav, sr = torchaudio.load(audio_path)
            except Exception as backend_err:
                logger.debug(f"torchaudio failed ({backend_err}), falling back to soundfile")
                import soundfile as sf
                wav_np, sr = sf.read(audio_path)
                wav = torch.from_numpy(wav_np).float()
                if wav.ndim == 1:
                    wav = wav.unsqueeze(0)  # [1, L]
                else:
                    wav = wav.t() # [C, L]
            
            if wav.shape[0] > 1:
                wav = wav.mean(0, keepdim=True)
            wav = wav.squeeze(0)
            if sr != TARGET_SR:
                wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
        except Exception as e:
            raise ValueError(f'Audio loading failed entirely: {e}') from e

        # 2. Pad if too short (Wav2Vec2 expects chunk lengths around ~4s for best representation matching training)
        # Note: Wav2Vec2 can handle arbitrary length inputs, so we don't crop if it's long, only pad if too short.
        if len(wav) < MIN_SAMPLES:
            wav = F.pad(wav, (0, MIN_SAMPLES - len(wav)))

        # 3. Normalize via Wav2Vec2FeatureExtractor (zero-mean, unit-variance)
        norm = self.fe(wav.numpy(), sampling_rate=TARGET_SR, return_tensors='pt', padding=False)
        input_tensor = norm.input_values.to(self.device)

        # 4. Forward Pass
        with torch.no_grad():
            logit = self.model(input_tensor)
            score = torch.sigmoid(logit).item()

        # 5. Determine Result
        label = 'FAKE' if score >= self.threshold else 'REAL'
        margin = abs(score - self.threshold)
        confidence = 'HIGH' if margin >= 0.25 else ('MEDIUM' if margin >= 0.10 else 'LOW')

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return {
            'label':            label,
            'score':            round(score, 4),
            'confidence':       confidence,
            'threshold_used':   round(self.threshold, 4),
            'mode':             self.mode,
            'time_ms':          round(elapsed_ms, 1),
            'file_name':        Path(audio_path).name,
        }

if __name__ == '__main__':
    import sys
    import json
    import argparse

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

    parser = argparse.ArgumentParser(description='CIA-FG DeepFake Voice Detector (Phase 11)')
    parser.add_argument('audio',         help='Path to audio file (.wav/.mp3/.flac)')
    parser.add_argument('--model',       default='models/w2v_best.pt')
    parser.add_argument('--device',      default='auto', choices=['auto', 'cuda', 'cpu'])
    args = parser.parse_args()

    engine = DeepFakeInference(model_path=args.model, device=args.device)
    result = engine.predict(args.audio)

    print('\n' + '=' * 55)
    print(f'  FILE     : {args.audio}')
    print(f'  RESULT   : {result["label"]}  (confidence: {result["confidence"]})')
    print(f'  SCORE    : {result["score"]:.4f}  (threshold: {result["threshold_used"]:.4f})')
    print(f'  MODE     : {result["mode"]}')
    print(f'  TIME     : {result["time_ms"]:.1f} ms')
    print('=' * 55 + '\n')
    print(json.dumps(result, indent=2))

"""
DeepFake Voice Detector — Source Package
=========================================
Top-level package for the Codec-Aware Multi-Spectrogram Transformer Ensemble.

Subpackages:
    - preprocessing: Audio loading, phone channel simulation, codec augmentation
    - features: Mel, CQT, and Phase spectrogram extraction
    - models: Transformer branches, codec classifier, adaptive fusion, full model
    - training: Dataset, loss functions, trainer, continual learning
    - evaluation: Metrics, per-codec evaluation, calibration, visualization
    - deployment: ONNX export, FastAPI server, decision engine
"""

__version__ = "1.0.0"
__author__ = "Pushkal"

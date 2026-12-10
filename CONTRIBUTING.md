# Contributing to DeepFake Voice Detector

Thank you for considering contributing! This is a research-grade system targeting ICASSP/Interspeech publication quality. Every contribution must maintain that standard.

---

## 📑 Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Development Setup](#development-setup)
- [Project Structure](#project-structure)
- [Coding Standards](#coding-standards)
- [Testing Requirements](#testing-requirements)
- [Branch Strategy](#branch-strategy)
- [Pull Request Process](#pull-request-process)
- [Commit Message Format](#commit-message-format)
- [Reporting Issues](#reporting-issues)

---

## Code of Conduct

This project adheres to the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By participating, you agree to uphold it.

---

## Development Setup

### Prerequisites

- Python ≥ 3.9
- `ffmpeg` installed system-wide (`apt install ffmpeg` / `brew install ffmpeg`)
- CUDA-capable GPU recommended for training (CPU works for testing)

### Installation

```bash
# 1. Fork the repository on GitHub, then clone your fork
git clone https://github.com/PushkarPrabhath27/Deepfake-voice-detector.git
cd Deepfake-voice-detector

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install in editable mode with dev dependencies
pip install -e ".[dev]"

# 4. Install pre-commit hooks
pip install pre-commit
pre-commit install

# 5. Copy environment template
cp .env.example .env
# Edit .env with your WANDB_API_KEY and DATA_ROOT
```

### Verify Setup

```bash
# All unit tests must pass before you start
pytest tests/unit/ -v
```

---

## Project Structure

```
src/
├── preprocessing/   # Audio loading, phone channel simulation, privacy pipeline
├── features/        # Mel, CQT, Phase spectrogram extractors
├── models/          # Transformer branches, codec classifier, adaptive fusion
├── training/        # Loss functions, trainer, continual learning (EWC)
├── evaluation/      # EER, min-DCF, ECE, bias evaluator, visualizer
└── deployment/      # ONNX exporter, FastAPI server, decision engine

tests/
├── unit/            # Per-module unit tests (no disk I/O, <2s each)
├── integration/     # End-to-end pipeline tests
└── adversarial/     # Robustness + fairness tests

configs/             # YAML configuration (do not hardcode hyperparameters)
scripts/             # CLI entry points: train, evaluate, preprocess, demo
```

---

## Coding Standards

All code in this repository must pass the following checks (enforced by pre-commit):

### Formatters

```bash
black src/ tests/ scripts/          # Auto-formatter (line length = 88)
isort src/ tests/ scripts/          # Import sorter
```

### Linters

```bash
flake8 src/ tests/ scripts/         # Style + syntax (E501 ignored for docstrings)
mypy src/                           # Static type checking
```

### Style Rules (Non-Negotiable)

1. **Type hints everywhere** — every function parameter and return value must be annotated
2. **Google-style docstrings** — every public class and method, including `Args`, `Returns`, `Raises`
3. **No magic numbers** — use named constants or pull values from `configs/`
4. **`logging` over `print`** — every module has a `logger = logging.getLogger(__name__)`
5. **No global mutable state** — configuration through constructors only
6. **Error handling** — I/O operations wrapped in try-except with contextual log messages

### Example of Compliant Code

```python
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

PEAK_NORMALIZE_EPS: float = 1e-8


def peak_normalize(audio: np.ndarray, eps: float = PEAK_NORMALIZE_EPS) -> np.ndarray:
    """Normalize audio to peak amplitude of 1.0.

    Args:
        audio: Input audio array of arbitrary amplitude.
        eps: Small constant to prevent division by zero for silent audio.

    Returns:
        Peak-normalized audio in [-1.0, 1.0] range.
    """
    peak = np.max(np.abs(audio))
    if peak > eps:
        return audio / peak
    logger.warning("Near-silent audio detected; skipping normalization.")
    return audio
```

---

## Testing Requirements

- **Minimum coverage:** 85% (enforced in CI)
- Every new function must have at least one unit test
- Unit tests must be self-contained (no disk I/O — use generated synthetic signals)
- Unit tests must run in < 2 seconds each
- Test files live in `tests/unit/test_<module_name>.py`

### Running Tests

```bash
# Unit tests only (fast)
pytest tests/unit/ -v

# Full suite with coverage
pytest tests/ --cov=src --cov-report=term-missing --cov-fail-under=85

# Specific test file
pytest tests/unit/test_adaptive_fusion.py -v

# Generate HTML coverage report
pytest tests/ --cov=src --cov-report=html
open htmlcov/index.html
```

---

## Branch Strategy

| Branch | Purpose |
|---|---|
| `main` | Stable, tagged releases only |
| `develop` | Integration branch — all PRs target here |
| `feature/<name>` | New features or modules |
| `fix/<name>` | Bug fixes |
| `paper/<name>` | Paper-related experiments (ablations, figures) |
| `chore/<name>` | Documentation, CI, dependency updates |

```bash
# Start a new feature
git checkout develop
git pull origin develop
git checkout -b feature/add-vctk-dataset-support
```

---

## Pull Request Process

1. **Open an issue first** for significant changes to discuss the approach
2. **Fork → branch → implement → test → PR** against `develop`
3. Your PR must include:
   - [ ] All new/changed code has type hints and docstrings
   - [ ] Unit tests for new functionality
   - [ ] Coverage does not drop below 85%
   - [ ] `black`, `isort`, `flake8`, `mypy` all pass with zero errors
   - [ ] No new hardcoded magic numbers — use config or constants
   - [ ] `CHANGELOG.md` entry under `[Unreleased]`
4. At least one maintainer review is required before merge
5. Squash-merge is preferred for clean history

---

## Commit Message Format

This project follows [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <short summary>

[optional body]

[optional footer: Closes #<issue-number>]
```

**Types:** `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`, `perf`

**Examples:**

```
feat(models): add sinusoidal positional encoding ablation flag
fix(preprocessing): handle zero-length audio in phone channel simulator
docs(readme): add Docker deployment guide
test(evaluation): add unit tests for per-codec EER computation
perf(features): cache CQT filter bank between MelExtractor instantiations
```

---

## Reporting Issues

Use GitHub Issues with the appropriate template:

- **🐛 Bug Report** — for crashes, wrong outputs, or regressions
- **✨ Feature Request** — for new capabilities or improvements

Please search existing issues before opening a new one.

---

*Questions? Open a GitHub Discussion.*

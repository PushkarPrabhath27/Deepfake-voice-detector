"""
DeepFake Voice Detector — Package Setup
========================================
Codec-Aware Multi-Spectrogram Transformer Ensemble for DeepFake Voice
Detection in Call Centers.
"""

from setuptools import setup, find_packages
from pathlib import Path


def read_requirements() -> list:
    """Read pinned dependencies from requirements.txt."""
    req_path = Path(__file__).parent / "requirements.txt"
    requirements = []
    with open(req_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                requirements.append(line)
    return requirements


setup(
    name="deepfake-voice-detector",
    version="1.0.0",
    description=(
        "Codec-Aware Multi-Spectrogram Transformer Ensemble for "
        "DeepFake Voice Detection in Call Centers"
    ),
    long_description=open("README.md", "r", encoding="utf-8").read()
    if Path("README.md").exists()
    else "",
    long_description_content_type="text/markdown",
    author="Pushkal",
    python_requires=">=3.9",
    packages=find_packages(where="."),
    package_dir={"": "."},
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-asyncio>=0.21.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "flake8>=6.1.0",
            "mypy>=1.7.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "dfv-train=scripts.train:main",
            "dfv-evaluate=scripts.evaluate:main",
            "dfv-serve=src.deployment.api_server:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)

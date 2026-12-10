"""
Streamlit Demo — Interactive Voice Deepfake Detector
======================================================
Upload audio → see real-time detection results with spectrogram
visualizations, uncertainty indicators, and codec analysis.

Author: Pushkal
"""

import os
import sys
import tempfile
import logging

import numpy as np

logger = logging.getLogger(__name__)


def run_demo():
    """Launch the Streamlit demo application."""
    import streamlit as st

    st.set_page_config(
        page_title="DeepFake Voice Detector",
        page_icon="🔊",
        layout="wide",
    )

    st.title("🔊 DeepFake Voice Detector")
    st.markdown(
        """
        **Codec-Aware Multi-Spectrogram Transformer Ensemble**

        Upload an audio file to analyze whether it's a genuine human voice
        or an AI-generated deepfake. The system identifies the codec used
        and provides uncertainty-calibrated predictions.
        """
    )

    # ── Sidebar ──────────────────────────────────────────────────────────
    st.sidebar.header("⚙️ Settings")
    mc_passes = st.sidebar.slider("MC Dropout Passes", 5, 50, 30)
    decision_threshold = st.sidebar.slider("Decision Threshold", 0.0, 1.0, 0.5)

    # ── Model Loading ────────────────────────────────────────────────────
    @st.cache_resource
    def load_model():
        try:
            import torch
            from src.models.full_model import DeepFakeDetector

            model = DeepFakeDetector()
            checkpoint_path = "checkpoints/best_model.pt"
            if os.path.exists(checkpoint_path):
                ckpt = torch.load(checkpoint_path, map_location="cpu")
                model.load_state_dict(ckpt["model_state_dict"])
                st.sidebar.success("✅ Model loaded from checkpoint")
            else:
                st.sidebar.warning("⚠️ No checkpoint found. Using random weights for demo.")
            model.eval()
            return model
        except Exception as e:
            st.sidebar.error(f"Model loading failed: {e}")
            return None

    model = load_model()

    # ── Upload ───────────────────────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Upload an audio file",
        type=["wav", "flac", "mp3", "ogg"],
    )

    if uploaded_file is not None:
        st.audio(uploaded_file, format="audio/wav")

        with st.spinner("Analyzing audio..."):
            try:
                # Save uploaded file
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                from src.preprocessing.audio_loader import load_audio
                from src.features.multi_spectrogram import MultiSpectrogramGenerator

                audio = load_audio(tmp_path, sample_rate=8000, segment_samples=16000)
                os.unlink(tmp_path)

                if audio is None:
                    st.error("Failed to load audio. Please try a different file.")
                    return

                # Generate spectrograms
                gen = MultiSpectrogramGenerator()
                specs = gen.generate(audio)

                # ── Display spectrograms ─────────────────────────────────
                import matplotlib.pyplot as plt

                col1, col2, col3 = st.columns(3)
                for col, name in zip([col1, col2, col3], ["mel", "cqt", "phase"]):
                    with col:
                        st.subheader(f"{name.upper()} Spectrogram")
                        fig, ax = plt.subplots(figsize=(6, 4))
                        spec_data = specs[name].numpy()
                        if spec_data.ndim == 3:
                            ax.imshow(spec_data[0], aspect="auto", origin="lower", cmap="magma")
                        ax.set_xlabel("Time Frame")
                        ax.set_ylabel("Frequency Bin")
                        st.pyplot(fig)
                        plt.close(fig)

                # ── Run inference ────────────────────────────────────────
                if model is not None:
                    import torch

                    mel = specs["mel"].unsqueeze(0)
                    cqt = specs["cqt"].unsqueeze(0)
                    phase = specs["phase"].unsqueeze(0)

                    result = model.forward_inference(
                        mel, cqt, phase, num_mc_passes=mc_passes
                    )

                    # ── Results ──────────────────────────────────────────
                    st.markdown("---")

                    is_fake = result.fused_probability > decision_threshold
                    label_color = "red" if is_fake else "green"
                    label_text = "🚨 DEEPFAKE DETECTED" if is_fake else "✅ GENUINE VOICE"

                    st.markdown(f"# :{label_color}[{label_text}]")

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Spoof Probability", f"{result.fused_probability:.2%}")
                    m2.metric("Confidence", f"{result.confidence_score:.2%}")
                    m3.metric("Uncertainty", f"{result.fused_uncertainty:.4f}")

                    # Branch analysis
                    st.subheader("Branch Analysis")
                    codec_names = ["G.711 µ-law", "G.711 A-law", "AMR-NB", "Opus", "GSM"]

                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.markdown("**Branch Weights (CIA-FG):**")
                        for name, weight in result.branch_weights.items():
                            st.progress(weight, text=f"{name}: {weight:.2%}")

                    with col_b:
                        st.markdown("**Detected Codec:**")
                        detected_idx = int(np.argmax(result.codec_probs))
                        for i, (cname, prob) in enumerate(zip(codec_names, result.codec_probs)):
                            marker = "→ " if i == detected_idx else "  "
                            st.text(f"{marker}{cname}: {prob:.2%}")

            except Exception as e:
                st.error(f"Error during analysis: {e}")
                logger.exception("Demo error")
    else:
        st.info("👆 Upload an audio file to get started.")


if __name__ == "__main__":
    run_demo()

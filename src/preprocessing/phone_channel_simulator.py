"""
Phone Channel Simulator — Real Telephone Degradation Pipeline
================================================================
Faithfully simulates the full degradation chain of a real telephone call:
downsample → codec encode/decode → additive noise → reverb → packet loss → μ-law.

This is the most critical preprocessing component. The codec encode/decode
uses real ffmpeg subprocess calls to produce authentic codec artifacts, not
approximations.

Author: Pushkal
"""

import gc
import logging
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
SUPPORTED_CODECS: List[str] = ["g711_ulaw", "g711_alaw", "amr_nb", "opus", "gsm"]

CODEC_INDEX: Dict[str, int] = {
    "g711_ulaw": 0,
    "g711_alaw": 1,
    "amr_nb": 2,
    "opus": 3,
    "gsm": 4,
}

AMR_NB_BITRATES: List[float] = [4.75, 5.15, 5.9, 6.7, 7.4, 7.95, 10.2, 12.2]
OPUS_BITRATES: List[int] = [6, 8, 12, 16, 20, 24]

# Check ffmpeg availability once at module load
_FFMPEG_AVAILABLE: bool = shutil.which("ffmpeg") is not None
if not _FFMPEG_AVAILABLE:
    logger.warning(
        "ffmpeg not found in PATH. Codec simulation will use numpy-based "
        "fallbacks (mu-law/a-law only). Install ffmpeg for full codec support."
    )


class PhoneChannelSimulator:
    """Simulates real telephone channel degradation for audio.

    Implements a 6-step pipeline:
        1. Downsample to 8kHz
        2. Codec encode/decode (via ffmpeg or numpy fallback)
        3. Additive noise (from MUSAN library if available)
        4. Room reverberation (via pyroomacoustics)
        5. Packet loss simulation (burst model)
        6. μ-law 8-bit companding

    The codec selection is returned alongside the processed audio because
    it becomes a label for the codec classifier branch.

    Args:
        noise_dir: Path to MUSAN noise library. If None, noise is skipped.
        codecs: List of codec names to randomly select from.
        codec_weights: Sampling weights for each codec.
        snr_min_db: Minimum SNR for additive noise.
        snr_max_db: Maximum SNR for additive noise.
        reverb_rt60_min: Minimum RT60 for reverberation.
        reverb_rt60_max: Maximum RT60 for reverberation.
        packet_loss_min: Minimum packet loss rate.
        packet_loss_max: Maximum packet loss rate.
        noise_prob: Probability of applying additive noise.
        reverb_prob: Probability of applying reverberation.
        packet_loss_prob: Probability of applying packet loss.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        noise_dir: Optional[str] = None,
        codecs: Optional[List[str]] = None,
        codec_weights: Optional[List[float]] = None,
        snr_min_db: float = 10.0,
        snr_max_db: float = 30.0,
        reverb_rt60_min: float = 0.1,
        reverb_rt60_max: float = 0.5,
        packet_loss_min: float = 0.05,
        packet_loss_max: float = 0.15,
        noise_prob: float = 0.6,
        reverb_prob: float = 0.4,
        packet_loss_prob: float = 0.3,
        seed: int = 42,
    ):
        self.noise_dir = noise_dir
        self.codecs = codecs or SUPPORTED_CODECS
        self.codec_weights = codec_weights or [0.30, 0.20, 0.20, 0.20, 0.10]
        self.snr_min_db = snr_min_db
        self.snr_max_db = snr_max_db
        self.reverb_rt60_min = reverb_rt60_min
        self.reverb_rt60_max = reverb_rt60_max
        self.packet_loss_min = packet_loss_min
        self.packet_loss_max = packet_loss_max
        self.noise_prob = noise_prob
        self.reverb_prob = reverb_prob
        self.packet_loss_prob = packet_loss_prob
        self.rng = np.random.RandomState(seed)

        # Normalize codec weights to sum to 1
        weight_sum = sum(self.codec_weights)
        self.codec_weights = [w / weight_sum for w in self.codec_weights]

        # Load noise file list if directory is provided
        self._noise_files: List[str] = []
        if noise_dir and os.path.isdir(noise_dir):
            self._noise_files = self._scan_noise_files(noise_dir)
            logger.info("Loaded %d noise files from %s", len(self._noise_files), noise_dir)

    def simulate(
        self,
        audio: np.ndarray,
        orig_sr: int,
        codec: Optional[str] = None,
    ) -> Tuple[np.ndarray, str]:
        """Apply full telephone channel degradation pipeline.

        Args:
            audio: Input audio waveform, float32, any sample rate.
            orig_sr: Original sample rate of the input audio.
            codec: Specific codec to apply. If None, randomly selected.

        Returns:
            Tuple of (degraded_audio_8khz, codec_name_used).
            degraded_audio is float32 at 8000 Hz.
            codec_name_used is needed as label for codec classifier.
        """
        # ── Step 1: Downsample to 8kHz ───────────────────────────────────
        target_sr = 8000
        if orig_sr != target_sr:
            audio = librosa.resample(
                audio,
                orig_sr=orig_sr,
                target_sr=target_sr,
                res_type="kaiser_best",
            )

        # ── Step 2: Codec simulation ─────────────────────────────────────
        if codec is None:
            codec = self.rng.choice(self.codecs, p=self.codec_weights)

        audio = self._apply_codec(audio, codec, target_sr)

        # ── Step 3: Additive noise ───────────────────────────────────────
        if self.rng.random() < self.noise_prob:
            audio = self._add_noise(audio, target_sr)

        # ── Step 4: Room reverberation ───────────────────────────────────
        if self.rng.random() < self.reverb_prob:
            audio = self._add_reverb(audio, target_sr)

        # ── Step 5: Packet loss ──────────────────────────────────────────
        if self.rng.random() < self.packet_loss_prob:
            audio = self._simulate_packet_loss(audio, target_sr)

        # ── Step 6: μ-law companding ─────────────────────────────────────
        audio = self._apply_mulaw_companding(audio)

        # Ensure output is float32
        audio = audio.astype(np.float32)

        return audio, codec

    # ═════════════════════════════════════════════════════════════════════════
    # Private Implementation Methods
    # ═════════════════════════════════════════════════════════════════════════

    def _apply_codec(self, audio: np.ndarray, codec: str, sr: int) -> np.ndarray:
        """Apply codec encode/decode via ffmpeg subprocess.

        Args:
            audio: Input audio at target sample rate.
            codec: Codec name to apply.
            sr: Sample rate (should be 8000).

        Returns:
            Codec-degraded audio.
        """
        if _FFMPEG_AVAILABLE:
            return self._apply_codec_ffmpeg(audio, codec, sr)
        else:
            return self._apply_codec_fallback(audio, codec)

    def _apply_codec_ffmpeg(self, audio: np.ndarray, codec: str, sr: int) -> np.ndarray:
        """Apply codec via real ffmpeg encode/decode.

        Uses unique temp filenames per call (UUID) for thread safety
        under parallel DataLoader workers.
        """
        # Generate unique temp file paths
        uid = uuid.uuid4().hex[:12]
        tmp_dir = tempfile.gettempdir()
        input_path = os.path.join(tmp_dir, f"dfv_in_{uid}.wav")
        encoded_path = os.path.join(tmp_dir, f"dfv_enc_{uid}")
        output_path = os.path.join(tmp_dir, f"dfv_out_{uid}.wav")

        try:
            # Write input audio to temp WAV
            sf.write(input_path, audio, sr, subtype="PCM_16")

            # Build ffmpeg command based on codec type
            encode_cmd, decode_cmd, enc_ext = self._build_ffmpeg_commands(
                codec, sr, input_path, encoded_path, output_path
            )
            encoded_path_full = f"{encoded_path}{enc_ext}"

            # Suppress stderr unless DEBUG mode
            stderr_target = None if os.environ.get("DEBUG") == "1" else subprocess.DEVNULL

            # Encode
            result = subprocess.run(
                encode_cmd,
                stderr=stderr_target,
                stdout=subprocess.DEVNULL,
                timeout=10,
            )
            if result.returncode != 0:
                logger.warning("ffmpeg encode failed for codec %s, using original", codec)
                return audio

            # Decode back to WAV
            result = subprocess.run(
                decode_cmd,
                stderr=stderr_target,
                stdout=subprocess.DEVNULL,
                timeout=10,
            )
            if result.returncode != 0:
                logger.warning("ffmpeg decode failed for codec %s, using original", codec)
                return audio

            # Read decoded audio
            decoded_audio, dec_sr = sf.read(output_path, dtype="float32")
            if dec_sr != sr:
                decoded_audio = librosa.resample(
                    decoded_audio, orig_sr=dec_sr, target_sr=sr
                )

            return decoded_audio

        except subprocess.TimeoutExpired:
            logger.warning("ffmpeg timed out for codec %s, using original", codec)
            return audio
        except Exception as e:
            logger.warning("Codec simulation failed for %s: %s, using original", codec, str(e))
            return audio
        finally:
            # Clean up temp files — ALWAYS runs
            for path in [input_path, f"{encoded_path}{enc_ext}", output_path]:
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except OSError:
                    pass

    def _build_ffmpeg_commands(
        self,
        codec: str,
        sr: int,
        input_path: str,
        encoded_path: str,
        output_path: str,
    ) -> Tuple[list, list, str]:
        """Build ffmpeg encode and decode command lists.

        Args:
            codec: Codec name.
            sr: Sample rate.
            input_path: Path to input WAV.
            encoded_path: Base path for encoded file (without extension).
            output_path: Path for output WAV.

        Returns:
            Tuple of (encode_cmd, decode_cmd, encoded_file_extension).
        """
        if codec == "g711_ulaw":
            ext = ".wav"
            encode_cmd = [
                "ffmpeg", "-y", "-i", input_path,
                "-acodec", "pcm_mulaw", "-ar", str(sr), "-ac", "1",
                f"{encoded_path}{ext}",
            ]
            decode_cmd = [
                "ffmpeg", "-y", "-i", f"{encoded_path}{ext}",
                "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1",
                output_path,
            ]

        elif codec == "g711_alaw":
            ext = ".wav"
            encode_cmd = [
                "ffmpeg", "-y", "-i", input_path,
                "-acodec", "pcm_alaw", "-ar", str(sr), "-ac", "1",
                f"{encoded_path}{ext}",
            ]
            decode_cmd = [
                "ffmpeg", "-y", "-i", f"{encoded_path}{ext}",
                "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1",
                output_path,
            ]

        elif codec == "amr_nb":
            ext = ".amr"
            bitrate = self.rng.choice(AMR_NB_BITRATES)
            encode_cmd = [
                "ffmpeg", "-y", "-i", input_path,
                "-acodec", "libopencore_amrnb", "-ar", "8000", "-ac", "1",
                "-b:a", f"{bitrate}k",
                f"{encoded_path}{ext}",
            ]
            decode_cmd = [
                "ffmpeg", "-y", "-i", f"{encoded_path}{ext}",
                "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1",
                output_path,
            ]

        elif codec == "opus":
            ext = ".ogg"
            bitrate = self.rng.choice(OPUS_BITRATES)
            encode_cmd = [
                "ffmpeg", "-y", "-i", input_path,
                "-acodec", "libopus", "-ar", "8000", "-ac", "1",
                "-b:a", f"{bitrate}k",
                "-vbr", "off",
                f"{encoded_path}{ext}",
            ]
            decode_cmd = [
                "ffmpeg", "-y", "-i", f"{encoded_path}{ext}",
                "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1",
                output_path,
            ]

        elif codec == "gsm":
            ext = ".gsm"
            encode_cmd = [
                "ffmpeg", "-y", "-i", input_path,
                "-acodec", "gsm", "-ar", "8000", "-ac", "1",
                f"{encoded_path}{ext}",
            ]
            decode_cmd = [
                "ffmpeg", "-y", "-i", f"{encoded_path}{ext}",
                "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1",
                output_path,
            ]

        else:
            raise ValueError(f"Unsupported codec: {codec}")

        return encode_cmd, decode_cmd, ext

    def _apply_codec_fallback(self, audio: np.ndarray, codec: str) -> np.ndarray:
        """Numpy-based codec approximation when ffmpeg is unavailable.

        Provides mathematically equivalent μ-law and A-law companding.
        For AMR-NB, Opus, and GSM, applies quantization noise approximation.
        """
        if codec in ("g711_ulaw", "g711_alaw"):
            if codec == "g711_ulaw":
                return self._mulaw_encode_decode(audio, mu=255)
            else:
                return self._alaw_encode_decode(audio)
        else:
            # For AMR/Opus/GSM without ffmpeg: apply stronger quantization
            # noise to approximate parametric codec artifacts
            bits = {"amr_nb": 6, "opus": 7, "gsm": 5}.get(codec, 8)
            levels = 2 ** bits
            quantized = np.round(audio * (levels / 2)) / (levels / 2)
            # Add slight noise to simulate parametric coding artifacts
            noise = self.rng.normal(0, 0.005, size=audio.shape).astype(np.float32)
            return np.clip(quantized + noise, -1.0, 1.0)

    def _add_noise(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Add noise from MUSAN library at random SNR.

        Args:
            audio: Clean audio at target sample rate.
            sr: Sample rate.

        Returns:
            Noisy audio.
        """
        if not self._noise_files:
            # Generate synthetic noise if no noise library
            snr_db = self.rng.uniform(self.snr_min_db, self.snr_max_db)
            noise = self.rng.normal(0, 1, size=audio.shape).astype(np.float32)
            return self._mix_at_snr(audio, noise, snr_db)

        # Select and load a random noise file
        noise_path = self.rng.choice(self._noise_files)
        try:
            noise, noise_sr = librosa.load(noise_path, sr=sr, mono=True)
        except Exception:
            logger.debug("Failed to load noise file: %s", noise_path)
            return audio

        # Match noise length to audio
        if len(noise) < len(audio):
            # Tile noise to match length
            repeats = (len(audio) // len(noise)) + 1
            noise = np.tile(noise, repeats)
        noise = noise[: len(audio)]

        # Random SNR
        snr_db = self.rng.uniform(self.snr_min_db, self.snr_max_db)
        return self._mix_at_snr(audio, noise, snr_db)

    def _add_reverb(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply room reverberation using pyroomacoustics.

        Args:
            audio: Input audio.
            sr: Sample rate.

        Returns:
            Reverberant audio.
        """
        try:
            import pyroomacoustics as pra

            rt60 = self.rng.uniform(self.reverb_rt60_min, self.reverb_rt60_max)

            # Random small room dimensions (meters)
            room_x = self.rng.uniform(3.0, 8.0)
            room_y = self.rng.uniform(3.0, 6.0)
            room_z = self.rng.uniform(2.5, 3.5)

            # Compute absorption from RT60 using Sabine's formula
            e_absorption, max_order = pra.inverse_sabine(rt60, [room_x, room_y, room_z])

            # Cap max_order to prevent excessive computation
            max_order = min(max_order, 15)

            # Create room
            room = pra.ShoeBox(
                [room_x, room_y, room_z],
                fs=sr,
                materials=pra.Material(e_absorption),
                max_order=max_order,
            )

            # Place source and microphone at random positions
            src_pos = [
                self.rng.uniform(0.5, room_x - 0.5),
                self.rng.uniform(0.5, room_y - 0.5),
                self.rng.uniform(1.0, 2.0),
            ]
            mic_pos = [
                self.rng.uniform(0.5, room_x - 0.5),
                self.rng.uniform(0.5, room_y - 0.5),
                self.rng.uniform(1.0, 2.0),
            ]

            room.add_source(src_pos, signal=audio)
            room.add_microphone(mic_pos)

            room.simulate()
            reverberant = room.mic_signals[0, : len(audio)]

            # Normalize to prevent clipping
            peak = np.max(np.abs(reverberant))
            if peak > 0:
                reverberant = reverberant * (np.max(np.abs(audio)) / peak)

            return reverberant.astype(np.float32)

        except ImportError:
            logger.debug("pyroomacoustics not available, skipping reverb")
            return audio
        except Exception as e:
            logger.debug("Reverb simulation failed: %s", str(e))
            return audio

    def _simulate_packet_loss(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Simulate burst packet loss in telephone network.

        Uses a burst model where losing a packet increases the probability
        of losing adjacent packets (more realistic than i.i.d. loss).

        Args:
            audio: Input audio.
            sr: Sample rate.

        Returns:
            Audio with zero-filled dropped packets.
        """
        packet_size = int(0.020 * sr)  # 20ms packets = 160 samples at 8kHz
        num_packets = len(audio) // packet_size
        base_loss_rate = self.rng.uniform(self.packet_loss_min, self.packet_loss_max)

        # Burst model: P(loss | previous_lost) = 2 * base_rate
        burst_multiplier = 2.0
        previous_lost = False
        result = audio.copy()

        for i in range(num_packets):
            if previous_lost:
                loss_prob = min(base_loss_rate * burst_multiplier, 0.5)
            else:
                loss_prob = base_loss_rate

            if self.rng.random() < loss_prob:
                start = i * packet_size
                end = start + packet_size
                result[start:end] = 0.0
                previous_lost = True
            else:
                previous_lost = False

        return result

    def _apply_mulaw_companding(self, audio: np.ndarray, mu: int = 255) -> np.ndarray:
        """Apply 8-bit μ-law companding (encode then decode).

        Simulates the final telephone quantization step, separate from
        the G.711 codec step.

        Args:
            audio: Input audio in [-1, 1] range.
            mu: μ-law compression parameter (255 for 8-bit).

        Returns:
            μ-law quantized audio.
        """
        return self._mulaw_encode_decode(audio, mu=mu)

    # ═════════════════════════════════════════════════════════════════════════
    # Utility Methods
    # ═════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _mulaw_encode_decode(audio: np.ndarray, mu: int = 255) -> np.ndarray:
        """μ-law encode to 8-bit integer then decode back to float.

        Args:
            audio: Input audio in [-1, 1] range.
            mu: Compression parameter.

        Returns:
            μ-law quantized audio.
        """
        # Clip to [-1, 1]
        audio = np.clip(audio, -1.0, 1.0)

        # Encode: compress dynamic range
        sign = np.sign(audio)
        magnitude = np.log1p(mu * np.abs(audio)) / np.log1p(mu)
        encoded = sign * magnitude

        # Quantize to 8-bit (256 levels)
        quantized = np.round(encoded * 128) / 128

        # Decode: expand dynamic range
        sign_q = np.sign(quantized)
        magnitude_q = np.abs(quantized)
        decoded = sign_q * (1.0 / mu) * ((1.0 + mu) ** magnitude_q - 1.0)

        return decoded.astype(np.float32)

    @staticmethod
    def _alaw_encode_decode(audio: np.ndarray, a: float = 87.6) -> np.ndarray:
        """A-law encode to 8-bit integer then decode back to float.

        Args:
            audio: Input audio in [-1, 1] range.
            a: A-law compression parameter (87.6 standard).

        Returns:
            A-law quantized audio.
        """
        audio = np.clip(audio, -1.0, 1.0)
        abs_audio = np.abs(audio)
        sign = np.sign(audio)

        # Encode
        mask_low = abs_audio < (1.0 / a)
        encoded = np.where(
            mask_low,
            a * abs_audio / (1.0 + np.log(a)),
            (1.0 + np.log(a * abs_audio + 1e-10)) / (1.0 + np.log(a)),
        )
        encoded = sign * encoded

        # Quantize to 8-bit
        quantized = np.round(encoded * 128) / 128

        # Decode
        abs_q = np.abs(quantized)
        sign_q = np.sign(quantized)
        threshold = 1.0 / (1.0 + np.log(a))

        decoded = np.where(
            abs_q < threshold,
            abs_q * (1.0 + np.log(a)) / a,
            np.exp(abs_q * (1.0 + np.log(a)) - 1.0) / a,
        )
        decoded = sign_q * decoded

        return decoded.astype(np.float32)

    @staticmethod
    def _mix_at_snr(
        signal: np.ndarray, noise: np.ndarray, snr_db: float
    ) -> np.ndarray:
        """Mix signal with noise at a specified SNR.

        Args:
            signal: Clean signal.
            noise: Noise signal (same length as signal).
            snr_db: Target SNR in decibels.

        Returns:
            Mixed signal.
        """
        signal_power = np.mean(signal ** 2) + 1e-10
        noise_power = np.mean(noise ** 2) + 1e-10
        snr_linear = 10.0 ** (snr_db / 10.0)

        noise_scale = np.sqrt(signal_power / (noise_power * snr_linear))
        mixed = signal + noise_scale * noise

        # Prevent clipping
        peak = np.max(np.abs(mixed))
        if peak > 1.0:
            mixed = mixed / peak

        return mixed.astype(np.float32)

    @staticmethod
    def _scan_noise_files(noise_dir: str) -> List[str]:
        """Scan directory recursively for audio files.

        Args:
            noise_dir: Root directory of noise library.

        Returns:
            List of absolute file paths.
        """
        extensions = {".wav", ".flac", ".mp3", ".ogg"}
        noise_files = []
        for root, _, files in os.walk(noise_dir):
            for fname in files:
                if Path(fname).suffix.lower() in extensions:
                    noise_files.append(os.path.join(root, fname))
        return noise_files

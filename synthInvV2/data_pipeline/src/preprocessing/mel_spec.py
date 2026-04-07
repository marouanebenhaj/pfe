"""
Multi-scale mel spectrogram extraction for synthInvV2.

Key changes vs pfe/pfeNewMels:
  - ref=1.0 instead of ref=np.max  (absolute dB, preserves amplitude info)
  - 3 spectrograms per audio: fine / mid / coarse
  - Keeps harmonic vector extraction from pfeNewMels
  - No hardcoded absolute paths
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import librosa

from src.utils.logger import get_logger
from config.parameters_config import MULTISCALE_CONFIG, MEL_CONFIG

logger = get_logger(__name__)


# ============================================================
# Harmonic structure
# ============================================================

def extract_harmonic_energy(y: np.ndarray, sr: int, f0: float, n_harmonics: int = 24) -> np.ndarray:
    """Extract harmonic peak magnitudes at k*f0 from a high-res STFT."""
    if f0 <= 0:
        return np.zeros(n_harmonics, dtype=np.float32)

    n_fft = 4096
    S_linear = np.abs(librosa.stft(y, n_fft=n_fft))
    spectrum = np.mean(S_linear, axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    harmonic_energies = []
    for k in range(1, n_harmonics + 1):
        target_f = f0 * k
        if target_f >= sr / 2:
            harmonic_energies.append(0.0)
            continue
        idx = np.argmin(np.abs(freqs - target_f))
        harmonic_energies.append(spectrum[idx])

    return np.array(harmonic_energies, dtype=np.float32)


# ============================================================
# Audio descriptors (kept from pfeNewMels for JSONL metadata)
# ============================================================

def extract_audio_descriptors(y: np.ndarray, sr: int) -> Dict[str, float]:
    """Scalar audio descriptors added to the JSONL row."""
    sc = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    norm_centroid = float(np.mean(sc) / (sr / 2))

    sf_feat = librosa.feature.spectral_flatness(y=y)[0]
    avg_flatness = float(np.mean(sf_feat))

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
    norm_rolloff = float(np.mean(rolloff) / (sr / 2))

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=2048, hop_length=512)
    avg_contrast = float(np.mean(contrast))

    zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=512)[0]
    avg_zcr = float(np.mean(zcr))

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    avg_rms = float(np.mean(rms))

    rms_norm = rms / (np.max(rms) + 1e-8)
    attack_idx = np.argmax(rms_norm > 0.9)
    attack_time = float((attack_idx * 512) / sr)

    return {
        "spectral_centroid": norm_centroid,
        "spectral_flatness": avg_flatness,
        "norm_rolloff": norm_rolloff,
        "avg_contrast": avg_contrast,
        "avg_zcr": avg_zcr,
        "avg_rms": avg_rms,
        "attack_time": attack_time,
    }


# ============================================================
# Single-scale mel spectrogram
# ============================================================

def wav_to_mel_scale(
    y: np.ndarray,
    sr: int,
    n_fft: int,
    hop_length: int,
    n_mels: int = 128,
    fmin: float = 20.0,
    fmax: float = 12000.0,
) -> np.ndarray:
    """
    Compute a single mel spectrogram in absolute dB (ref=1.0).
    Returns float32 array of shape (n_mels, T).
    """
    S = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmin=fmin,
        fmax=fmax,
        power=MEL_CONFIG["power"],
    )
    # ref=1.0 → absolute dB, not relative to per-file max
    mel_db = librosa.power_to_db(S, ref=1.0).astype(np.float32)
    return mel_db


# ============================================================
# Multi-scale extraction (main entry point)
# ============================================================

def wav_to_multiscale_features(
    wav_path: Path,
    f0: float,
    sr: int = 44100,
) -> Dict[str, Any]:
    """
    Full feature extraction for one audio file:
      - 3 mel spectrograms (fine / mid / coarse), all at ref=1.0
      - 24-element harmonic vector
      - 7 scalar audio descriptors
    """
    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)

    # 3 mel spectrograms
    mels: Dict[str, np.ndarray] = {}
    for scale_name, scale_cfg in MULTISCALE_CONFIG.items():
        mels[scale_name] = wav_to_mel_scale(
            y, sr,
            n_fft=scale_cfg["n_fft"],
            hop_length=scale_cfg["hop_length"],
            n_mels=MEL_CONFIG["n_mels"],
            fmin=MEL_CONFIG["fmin"],
            fmax=MEL_CONFIG["fmax"],
        )

    harmonic_vec = extract_harmonic_energy(y, sr, f0)
    descriptors = extract_audio_descriptors(y, sr)

    return {
        "mel_fine":   mels["fine"],
        "mel_mid":    mels["mid"],
        "mel_coarse": mels["coarse"],
        "harmonic_vec": harmonic_vec,
        **descriptors,
    }


# ============================================================
# Dataset pipeline function
# ============================================================

def audio_to_multiscale_jsonl(
    input_jsonl: Path,
    output_jsonl: Path,
    spectrograms_dir: Path,
    harmonic_dir: Path,
    audio_dir: Path,
    sr: int = 44100,
    overwrite: bool = False,
) -> tuple[int, int]:
    """
    Process combined_no_silence.jsonl → combined_with_specs.jsonl.

    For each row:
      - Resolves audio path via audio_dir (uses filename only, not full stored path)
      - Extracts 3 mel specs → saves as {preset_id}_note{n}_{scale}.npy
      - Extracts harmonic vec → saves as {preset_id}_note{n}_harm.npy
      - Appends spec_fine_path, spec_mid_path, spec_coarse_path, harmonic_vec_path,
        and 7 scalar descriptor fields to the JSONL row
    """
    spectrograms_dir.mkdir(parents=True, exist_ok=True)
    harmonic_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    errors = 0

    with input_jsonl.open("r", encoding="utf-8") as fin, \
         output_jsonl.open("w", encoding="utf-8") as fout:

        for i, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)

                # Resolve audio path: use filename from stored path, look in audio_dir
                stored_path = row.get("audio_file_path", "")
                filename = Path(stored_path).name
                wav_path = audio_dir / filename

                if not wav_path.exists():
                    logger.warning(f"[step7] Audio not found: {wav_path} — skipping")
                    errors += 1
                    continue

                preset_id = row.get("preset_id", f"row{i}")
                midi_note = int(row.get("midi_note", 60))
                stem = f"{preset_id}_note{midi_note}"

                # Output paths for all 3 scales
                path_fine   = spectrograms_dir / f"{stem}_fine.npy"
                path_mid    = spectrograms_dir / f"{stem}_mid.npy"
                path_coarse = spectrograms_dir / f"{stem}_coarse.npy"
                path_harm   = harmonic_dir / f"{stem}_harm.npy"

                if not path_mid.exists() or overwrite:
                    f0 = librosa.midi_to_hz(midi_note)
                    features = wav_to_multiscale_features(wav_path, f0, sr=sr)

                    np.save(path_fine,   features["mel_fine"])
                    np.save(path_mid,    features["mel_mid"])
                    np.save(path_coarse, features["mel_coarse"])
                    np.save(path_harm,   features["harmonic_vec"])

                    # Scalar descriptors
                    for desc_key in ["spectral_centroid", "spectral_flatness", "norm_rolloff",
                                     "avg_contrast", "avg_zcr", "avg_rms", "attack_time"]:
                        row[desc_key] = features[desc_key]

                # Always write paths (even if cached)
                row["spec_fine_path"]   = str(path_fine)
                row["spec_mid_path"]    = str(path_mid)
                row["spec_coarse_path"] = str(path_coarse)
                row["harmonic_vec_path"] = str(path_harm)
                # Keep a primary "spectrogram_path" pointing to mid for legacy compatibility
                row["spectrogram_path"] = str(path_mid)

                fout.write(json.dumps(row) + "\n")
                saved += 1

                if saved % 500 == 0:
                    logger.info(f"[step7] Processed {saved} samples...")

            except Exception as e:
                errors += 1
                logger.error(f"[step7] Error at line {i}: {e}")

    logger.info(f"[step7] Done. saved={saved}, errors={errors}")
    return saved, errors

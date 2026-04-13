"""
Multi-scale mel spectrogram extraction for synthInvV3.

Extracts 3 mel spectrograms per audio file (fine / mid / coarse) using
torchaudio on GPU. No harmonic vectors, no audio descriptors — mels only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import librosa
import torch
import torchaudio.transforms as T

from src.utils.logger import get_logger
from config.parameters_config import MULTISCALE_CONFIG, MEL_CONFIG

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_MEL_TRANSFORMS: Dict[str, T.MelSpectrogram] = {}

def _get_mel_transform(n_fft: int, hop_length: int) -> T.MelSpectrogram:
    key = f"{n_fft}_{hop_length}"
    if key not in _MEL_TRANSFORMS:
        _MEL_TRANSFORMS[key] = T.MelSpectrogram(
            sample_rate=44100,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=MEL_CONFIG["n_mels"],
            f_min=MEL_CONFIG["fmin"],
            f_max=MEL_CONFIG["fmax"],
            power=MEL_CONFIG["power"],
        ).to(_DEVICE)
    return _MEL_TRANSFORMS[key]

logger = get_logger(__name__)


def wav_to_mel_scale(
    y: np.ndarray,
    sr: int,
    n_fft: int,
    hop_length: int,
) -> np.ndarray:
    """Compute one mel spectrogram in absolute dB (ref=1.0). Returns float32 (n_mels, T)."""
    transform = _get_mel_transform(n_fft, hop_length)
    waveform = torch.from_numpy(y).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        S = transform(waveform).squeeze(0)
    return (10.0 * torch.log10(S.clamp(min=1e-10))).cpu().numpy().astype(np.float32)


def wav_to_multiscale_mels(wav_path: Path, sr: int = 44100) -> Dict[str, np.ndarray]:
    """Load audio and extract fine/mid/coarse mel spectrograms."""
    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    return {
        scale_name: wav_to_mel_scale(y, sr, scale_cfg["n_fft"], scale_cfg["hop_length"])
        for scale_name, scale_cfg in MULTISCALE_CONFIG.items()
    }


def audio_to_multiscale_jsonl(
    input_jsonl: Path,
    output_jsonl: Path,
    spectrograms_dir: Path,
    audio_dir: Path,
    sr: int = 44100,
    overwrite: bool = False,
    # kept for call-site compatibility — unused
    harmonic_dir: Path | None = None,
) -> tuple[int, int]:
    """
    Process combined_no_silence.jsonl → combined_with_specs.jsonl.

    For each row:
      - Resolves audio by filename from audio_dir (ignores stored path prefix)
      - Extracts 3 mel specs → {preset_id}_note{n}_{fine|mid|coarse}.npy
      - Appends spec_fine_path, spec_mid_path, spec_coarse_path to the row
    """
    spectrograms_dir.mkdir(parents=True, exist_ok=True)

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

                stored_path = row.get("audio_file_path", "")
                wav_path = audio_dir / Path(stored_path).name

                if not wav_path.exists():
                    logger.warning(f"[step7] Audio not found: {wav_path} — skipping")
                    errors += 1
                    continue

                preset_id = row.get("preset_id", f"row{i}")
                midi_note = int(row.get("midi_note", 60))
                stem = f"{preset_id}_note{midi_note}"

                path_fine   = spectrograms_dir / f"{stem}_fine.npy"
                path_mid    = spectrograms_dir / f"{stem}_mid.npy"
                path_coarse = spectrograms_dir / f"{stem}_coarse.npy"

                if not path_mid.exists() or overwrite:
                    mels = wav_to_multiscale_mels(wav_path, sr=sr)
                    np.save(path_fine,   mels["fine"])
                    np.save(path_mid,    mels["mid"])
                    np.save(path_coarse, mels["coarse"])

                row["spec_fine_path"]   = str(path_fine)
                row["spec_mid_path"]    = str(path_mid)
                row["spec_coarse_path"] = str(path_coarse)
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

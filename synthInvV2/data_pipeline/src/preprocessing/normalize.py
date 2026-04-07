"""
Normalization helpers for synthInvV2.

Supports:
  - Z-score normalization for each of the 3 mel scales independently
  - Peak normalization for harmonic vectors
  - Linear / log10 parameter normalization
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Any, Iterable, List, Tuple, Set

import numpy as np

from src.utils.logger import get_logger
from config.parameters_config import NORMALIZATION_CONFIG

logger = get_logger(__name__)

EPS = 1e-6
EPS_TIME = 1e-4

SCALE_NAMES = ("fine", "mid", "coarse")


# ── JSONL I/O ──────────────────────────────────────────────────────────────

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                logger.warning(f"[normalize] Skipping malformed JSON line in {path.name}")
    return rows


# ── Mel Z-score stats ──────────────────────────────────────────────────────

def compute_mel_stats_from_paths(
    spectrogram_paths: Iterable[str],
    eps: float = EPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Welford-style online mean/std computation over all frames."""
    sum_vec = None
    sumsq_vec = None
    count_frames = 0

    for sp in spectrogram_paths:
        try:
            spec = np.load(sp)                       # (n_mels, T)
            if sum_vec is None:
                n_mels = spec.shape[0]
                sum_vec   = np.zeros(n_mels, dtype=np.float64)
                sumsq_vec = np.zeros(n_mels, dtype=np.float64)
            sum_vec   += spec.sum(axis=1)
            sumsq_vec += (spec ** 2).sum(axis=1)
            count_frames += spec.shape[1]
        except Exception as e:
            logger.warning(f"[normalize] Failed to load spec: {sp} ({e})")

    if count_frames == 0 or sum_vec is None:
        raise RuntimeError("No frames found while computing Mel stats.")

    mean = sum_vec / count_frames
    var  = (sumsq_vec / count_frames) - (mean ** 2)
    std  = np.sqrt(np.maximum(var, eps))
    return mean.astype(np.float32), std.astype(np.float32)


def zscore_normalize_spectrogram(
    spec: np.ndarray,
    mel_mean: np.ndarray,
    mel_std: np.ndarray,
    eps: float = EPS,
) -> np.ndarray:
    return ((spec - mel_mean[:, None]) / (mel_std[:, None] + eps)).astype(np.float32)


def normalize_and_save_spectrogram(
    spectrogram_path: Path,
    out_dir: Path,
    mel_mean: np.ndarray,
    mel_std: np.ndarray,
    eps: float = EPS,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = np.load(spectrogram_path)
    spec_n = zscore_normalize_spectrogram(spec, mel_mean, mel_std, eps)
    out_path = out_dir / (spectrogram_path.stem + "_norm.npy")
    np.save(out_path, spec_n)
    return out_path


def save_mel_stats(out_npz: Path, mel_mean: np.ndarray, mel_std: np.ndarray) -> None:
    np.savez_compressed(out_npz, mel_mean=mel_mean, mel_std=mel_std, eps=np.array([EPS]))


def load_mel_stats(npz_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(npz_path)
    return data["mel_mean"], data["mel_std"]


# ── Harmonic vector normalization ──────────────────────────────────────────

def normalize_harmonic_vector(harm_path: Path, out_dir: Path) -> Path:
    """Peak-normalize 1D harmonic vector relative to strongest harmonic."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vec = np.load(harm_path)
    max_val = np.max(vec)
    vec_norm = vec / (max_val + EPS)
    out_path = out_dir / (harm_path.stem + "_norm.npy")
    np.save(out_path, vec_norm.astype(np.float32))
    return out_path


# ── Parameter normalization ────────────────────────────────────────────────

def normalize_pitch(midi: float | int) -> float:
    cfg = NORMALIZATION_CONFIG["pitch"]
    return float(np.clip((float(midi) - cfg["min"]) / (cfg["max"] - cfg["min"]), 0.0, 1.0))


def _norm_linear(x: float, xmin: float, xmax: float) -> float:
    return float(np.clip((x - xmin) / (xmax - xmin), 0.0, 1.0))


def _norm_log10(x: float, xmin: float, xmax: float) -> float:
    z    = math.log10(max(x, EPS_TIME))
    zmin = math.log10(max(xmin, EPS_TIME))
    zmax = math.log10(max(xmax, EPS_TIME))
    return float(np.clip((z - zmin) / (zmax - zmin), 0.0, 1.0))


def normalize_param(name: str, value: float) -> float:
    cfg = NORMALIZATION_CONFIG["parameters"][name]
    xmin, xmax = float(cfg["min"]), float(cfg["max"])
    if cfg.get("scale") == "log10":
        return _norm_log10(value, xmin, xmax)
    return _norm_linear(value, xmin, xmax)


def denormalize_param(name: str, value_norm: float) -> float:
    """Inverse of normalize_param — returns real-unit value."""
    cfg = NORMALIZATION_CONFIG["parameters"][name]
    xmin, xmax = float(cfg["min"]), float(cfg["max"])
    if cfg.get("scale") == "log10":
        zmin = math.log10(max(xmin, EPS_TIME))
        zmax = math.log10(max(xmax, EPS_TIME))
        z = value_norm * (zmax - zmin) + zmin
        return float(10 ** z)
    return float(value_norm * (xmax - xmin) + xmin)


# ── Row integration ────────────────────────────────────────────────────────

def normalize_row(
    row: Dict[str, Any],
    scale_stats: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out_spec_dir: Path,
    out_harm_dir: Path,
    eps: float = EPS,
) -> Dict[str, Any]:
    """
    Normalize one JSONL row in-place (copy):
      - 3 mel spectrograms (fine/mid/coarse) z-scored with per-scale stats
      - harmonic vector peak-normalized
      - pitch linear-normalized
      - 16 parameters normalized per NORMALIZATION_CONFIG
    """
    new_row = dict(row)

    # 1. Three mel scales
    for scale in SCALE_NAMES:
        path_key = f"spec_{scale}_path"
        norm_key = f"spec_{scale}_norm_path"
        if path_key in row:
            mean, std = scale_stats[scale]
            n_path = normalize_and_save_spectrogram(
                Path(row[path_key]), out_spec_dir / scale, mean, std, eps
            )
            new_row[norm_key] = str(n_path.as_posix())

    # Legacy key (mid scale)
    if "spec_mid_norm_path" in new_row:
        new_row["spectrogram_norm_path"] = new_row["spec_mid_norm_path"]

    # 2. Harmonic vector
    if "harmonic_vec_path" in row:
        n_h = normalize_harmonic_vector(Path(row["harmonic_vec_path"]), out_harm_dir)
        new_row["harmonic_vec_norm_path"] = str(n_h.as_posix())

    # 3. Pitch
    if "midi_note" in row:
        new_row["pitch_norm"] = normalize_pitch(row["midi_note"])

    # 4. Parameters
    norm_params: Dict[str, float] = {}
    for k in NORMALIZATION_CONFIG["parameters"].keys():
        if k in row:
            val = row[k]
            if isinstance(val, str):
                try:
                    val = float(val.split()[0])
                except Exception:
                    continue
            try:
                norm_params[k] = normalize_param(k, float(val))
            except Exception:
                pass

    new_row["normalized_params"] = norm_params
    new_row["norm_mode"] = "zscore_multiscale;peak_harm;param_cfg"
    return new_row


# ── Config persistence ─────────────────────────────────────────────────────

def copy_param_config_to_disk(out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(NORMALIZATION_CONFIG, f, ensure_ascii=False, indent=2)
    logger.info(f"[normalize] Wrote param scalers to {out_json}")

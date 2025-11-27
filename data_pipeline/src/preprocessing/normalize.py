from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Dict, Any, Iterable, List, Tuple, Set # Added Set

import numpy as np

from src.utils.logger import get_logger
from config.parameters_config import NORMALIZATION_CONFIG

from config.file_paths import (
    TRAIN_DIR,
    TEST_EVAL_DIR,
    NORM_SPECTROGRAMS_DIR,
    NORMALIZATION_DIR,
    NORM_STATS_PATH,
    PARAM_SCALERS_PATH,
)
TRAIN_JSONL=Path(TRAIN_DIR) / "train.jsonl"
EVAL_JSONL=Path(TEST_EVAL_DIR) / "eval.jsonl"
TEST_JSONL=Path(TEST_EVAL_DIR) / "test.jsonl"
TRAIN_NORM_JSONL=Path(TRAIN_DIR)/ "train_norm.jsonl"
EVAL_NORM_JSONL=Path(TEST_EVAL_DIR)/ "eval_norm.jsonl"
TEST_NORM_JSONL=Path(TEST_EVAL_DIR)/ "test_norm.jsonl"

NORMALIZATION_DIR.mkdir(parents=True, exist_ok=True) 
logger = get_logger(__name__)

# --------------------------- constants ---------------------------
EPS = 1e-6       # numeric stability for division
EPS_TIME = 1e-4  # avoid log10(0) for time-like params

# --------------------------- JSONL I/O ---------------------------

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

def get_processed_norm_paths(norm_jsonl_path: Path) -> Set[str]:
    """Reads an existing *_norm.jsonl and returns a set of input spectrogram_path keys (for checkpointing)."""
    processed_paths = set()
    if norm_jsonl_path.exists():
        logger.info(f"[normalize] Resuming from existing normalized file: {norm_jsonl_path}")
        rows = read_jsonl(norm_jsonl_path)
        # Checkpoint is based on the original spectrogram path
        for row in rows:
            if 'spectrogram_path' in row:
                processed_paths.add(row['spectrogram_path'])
    return processed_paths

# --------------------------- Spectrogram stats ---------------------------

def compute_mel_stats_from_paths(spectrogram_paths: Iterable[str], eps: float = EPS) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-Mel mean/std across all frames from a list of .npy spectrogram files.
    Assumes each spectrogram shape is [n_mels, n_frames].
    """
    sum_vec = None
    sumsq_vec = None
    count_frames = 0
    n_mels_ref = None

    for sp in spectrogram_paths:
        try:
            spec = np.load(sp)  # [n_mels, n_frames]
        except Exception as e:
            logger.warning(f"[normalize] Failed to load spec: {sp} ({e})")
            continue

        if spec.ndim != 2:
            logger.warning(f"[normalize] Bad spec shape (expect 2D): {sp} got {spec.shape}")
            continue

        if n_mels_ref is None:
            n_mels_ref = spec.shape[0]
            sum_vec = np.zeros(n_mels_ref, dtype=np.float64)
            sumsq_vec = np.zeros(n_mels_ref, dtype=np.float64)
        if spec.shape[0] != n_mels_ref:
            logger.warning(f"[normalize] Skip mismatched n_mels in {sp} (got {spec.shape[0]}, want {n_mels_ref})")
            continue

        sum_vec += spec.sum(axis=1)
        sumsq_vec += (spec ** 2).sum(axis=1)
        count_frames += spec.shape[1]

    if count_frames == 0 or n_mels_ref is None:
        raise RuntimeError("No frames found while computing Mel stats. Check your train spectrograms.")

    mean = sum_vec / count_frames
    var = (sumsq_vec / count_frames) - (mean ** 2)
    std = np.sqrt(np.maximum(var, eps))
    return mean.astype(np.float32), std.astype(np.float32)

def save_spectrogram_stats(out_npz: Path, mel_mean: np.ndarray, mel_std: np.ndarray, eps: float = EPS, used_paths: List[str] | None = None) -> None:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, mel_mean=mel_mean, mel_std=mel_std, eps=np.array([eps], dtype=np.float32),
                             computed_on=np.array(used_paths or [], dtype=object))

def load_spectrogram_stats(npz_path: Path) -> Dict[str, Any]:
    data = np.load(npz_path, allow_pickle=True)
    return {
        "mel_mean": data["mel_mean"],
        "mel_std": data["mel_std"],
        "eps": float(data["eps"][0]),
        "computed_on": data.get("computed_on", np.array([], dtype=object)).tolist(),
    }

def zscore_normalize_spectrogram(spec: np.ndarray, mel_mean: np.ndarray, mel_std: np.ndarray, eps: float = EPS) -> np.ndarray:
    return ((spec - mel_mean[:, None]) / (mel_std[:, None] + eps)).astype(np.float32)

def normalize_and_save_spectrogram(spectrogram_path: Path, out_dir: Path, mel_mean: np.ndarray, mel_std: np.ndarray, eps: float = EPS) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        spec = np.load(spectrogram_path)
    except Exception as e:
        # If loading fails, log and raise
        raise RuntimeError(f"Failed to load spectrogram for normalization: {spectrogram_path} - {e}")

    if spec.ndim != 2:
        raise ValueError(f"Spectrogram shape mismatch: Expected 2D, got {spec.ndim}D for {spectrogram_path}")

    spec_n = zscore_normalize_spectrogram(spec, mel_mean, mel_std, eps)
    out_path = out_dir / (Path(spectrogram_path).stem + "_norm.npy")
    
    try:
        np.save(out_path, spec_n.astype(np.float32))
    except Exception as e:
        # CRITICAL: Catch the I/O error and log the exact file that failed
        logger.error(f"[normalize] CRITICAL I/O ERROR saving normalized spec to {out_path}: {e}")
        # Re-raise to stop the entire step gracefully after logging
        raise
        
    return out_path

# --------------------------- Pitch scaling ---------------------------

def _pitch_cfg() -> Dict[str, Any]:
    return NORMALIZATION_CONFIG["pitch"]

def normalize_pitch(midi: float | int) -> float:
    cfg = _pitch_cfg()
    pmin, pmax = float(cfg["min"]), float(cfg["max"])
    return float(np.clip((float(midi) - pmin) / (pmax - pmin), 0.0, 1.0))

def denormalize_pitch(xhat: float) -> float:
    cfg = _pitch_cfg()
    pmin, pmax = float(cfg["min"]), float(cfg["max"])
    return float(pmin + float(xhat) * (pmax - pmin))

# --------------------------- Parameter scaling ---------------------------

def _param_cfg(name: str) -> Dict[str, Any]:
    params = NORMALIZATION_CONFIG["parameters"]
    if name not in params:
        raise KeyError(f"Parameter not in NORMALIZATION_CONFIG: {name}")
    return params[name]

def _norm_linear(x: float, xmin: float, xmax: float) -> float:
    return float(np.clip((x - xmin) / (xmax - xmin), 0.0, 1.0))

def _denorm_linear(xhat: float, xmin: float, xmax: float) -> float:
    return float(xmin + xhat * (xmax - xmin))

def _norm_log10(x: float, xmin: float, xmax: float) -> float:
    xmin_eff = max(xmin, EPS_TIME)
    xmax_eff = max(xmax, EPS_TIME)
    z = math.log10(max(x, EPS_TIME))
    zmin = math.log10(xmin_eff)
    zmax = math.log10(xmax_eff)
    return float(np.clip((z - zmin) / (zmax - zmin), 0.0, 1.0))

def _denorm_log10(xhat: float, xmin: float, xmax: float) -> float:
    xmin_eff = max(xmin, EPS_TIME)
    xmax_eff = max(xmax, EPS_TIME)
    zmin = math.log10(xmin_eff)
    zmax = math.log10(xmax_eff)
    z = zmin + xhat * (zmax - zmin)
    return float(10 ** z)

def normalize_param(name: str, value: float) -> float:
    cfg = _param_cfg(name)
    xmin, xmax = float(cfg["min"]), float(cfg["max"])
    scale = cfg.get("scale", "linear").lower()
    if scale == "linear":
        return _norm_linear(float(value), xmin, xmax)
    elif scale == "log10":
        return _norm_log10(float(value), xmin, xmax)
    else:
        raise ValueError(f"Unknown scale '{scale}' for parameter '{name}'")

def denormalize_param(name: str, xhat: float) -> float:
    cfg = _param_cfg(name)
    xmin, xmax = float(cfg["min"]), float(cfg["max"])
    scale = cfg.get("scale", "linear").lower()
    if scale == "linear":
        return _denorm_linear(float(xhat), xmin, xmax)
    elif scale == "log10":
        return _denorm_log10(float(xhat), xmin, xmax)
    else:
        raise ValueError(f"Unknown scale '{scale}' for parameter '{name}'")

def quantize_param_to_resolution(name: str, value: float) -> float:
    """
    Optional: snap a parameter value to the configured resolution (e.g., ~1001 steps).
    Quantization is performed in normalized space for uniform step size.
    """
    cfg = _param_cfg(name)
    res = int(cfg.get("resolution", 0))
    if res <= 1:
        return float(value)

    xmin, xmax = float(cfg["min"]), float(cfg["max"])
    scale = cfg.get("scale", "linear").lower()
    # normalize
    if scale == "linear":
        yhat = _norm_linear(value, xmin, xmax)
    elif scale == "log10":
        yhat = _norm_log10(value, xmin, xmax)
    else:
        raise ValueError(f"Unknown scale '{scale}' for parameter '{name}'")
    # snap
    step = 1.0 / (res - 1)
    yhat_q = round(yhat / step) * step
    # denormalize
    if scale == "linear":
        return _denorm_linear(yhat_q, xmin, xmax)
    else:
        return _denorm_log10(yhat_q, xmin, xmax)

def normalize_params_dict(params: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in params.items():
        if k in NORMALIZATION_CONFIG["parameters"]:
            out[k] = normalize_param(k, float(v))
    return out

# --------------------------- Row-level helper ---------------------------

def normalize_row(row: Dict[str, Any], mel_mean: np.ndarray, mel_std: np.ndarray, out_spec_dir: Path, eps: float = EPS) -> Dict[str, Any]:
    """
    Takes a dataset row (already numeric params/pitch), writes a normalized spectrogram,
    and attaches normalized fields:
      - spectrogram_norm_path
      - pitch_norm
      - normalized_params { ... }
    Returns a new row dict.
    """
    new_row = dict(row)

    # 1) Spectrogram
    spath = row.get("spectrogram_path")
    if spath:
        # Calls the function with robust I/O error handling
        norm_path = normalize_and_save_spectrogram(Path(spath), out_spec_dir, mel_mean, mel_std, eps)
        new_row["spectrogram_norm_path"] = str(norm_path.as_posix())

    # 2) Pitch
    if "midi_note" in row:
        new_row["pitch_norm"] = normalize_pitch(row["midi_note"])

    # 3) Parameters (assumes values already numeric)
    param_values = {k: row[k] for k in NORMALIZATION_CONFIG["parameters"].keys() if k in row}
    new_row["normalized_params"] = normalize_params_dict(param_values)

    new_row["norm_mode"] = "zscore_mel;linear_pitch;param_cfg"
    return new_row

# --------------------------- Split orchestration ---------------------------

def _iter_spec_paths_from_rows(rows: List[Dict[str, Any]]) -> List[str]:
    return [r["spectrogram_path"] for r in rows if "spectrogram_path" in r]

def compute_and_save_train_mel_stats(train_jsonl: Path, out_npz: Path = NORM_STATS_PATH) -> Tuple[np.ndarray, np.ndarray]:
    rows = read_jsonl(train_jsonl)
    spec_paths = _iter_spec_paths_from_rows(rows)
    mel_mean, mel_std = compute_mel_stats_from_paths(spec_paths)
    save_spectrogram_stats(out_npz, mel_mean, mel_std, EPS, used_paths=spec_paths)
    logger.info(f"[normalize] Saved spectrogram stats to {out_npz}")
    return mel_mean, mel_std

def copy_param_config_to_disk(out_json: Path = PARAM_SCALERS_PATH) -> None:
    """
    Optional convenience: persist your NORMALIZATION_CONFIG to JSON for auditing/inference.
    """
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(NORMALIZATION_CONFIG, f, ensure_ascii=False, indent=2)
    logger.info(f"[normalize] Wrote param scalers config to {out_json}")

def apply_normalization_to_split(split_jsonl: Path, out_jsonl: Path, mel_mean: np.ndarray, mel_std: np.ndarray, out_spec_dir: Path = NORM_SPECTROGRAMS_DIR) -> None:
    input_rows = read_jsonl(split_jsonl)
    
    # --- Checkpointing / Resuming ---
    processed_paths = get_processed_norm_paths(out_jsonl)
    
    total_rows = len(input_rows)
    skipped_count = len(processed_paths)
    
    # If the output file already exists and has content, open it in append mode. Otherwise, open in write mode.
    mode = "a" if skipped_count > 0 else "w"

    logger.info(f"[normalize] Starting {split_jsonl.name}: {total_rows} total rows. {skipped_count} already normalized (skipping).")
    
    rows_written = 0

    # Write line-by-line (loses atomicity of the JSONL, but allows resuming after crash)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open(mode, encoding="utf-8") as f:
        for i, row in enumerate(input_rows):
            input_path = row.get("spectrogram_path")
            
            if input_path and input_path in processed_paths:
                # This row was already processed in a previous run, skip it.
                continue 

            try:
                # Process the row (saves the normalized spectrogram and returns the new row dict)
                norm_row = normalize_row(row, mel_mean, mel_std, out_spec_dir)
            except Exception as e:
                # If an error occurs during processing (e.g., failed I/O in normalize_and_save_spectrogram),
                # log the failure and stop gracefully.
                logger.error(f"[normalize] Failed to process row {i} from {split_jsonl.name}. Error: {e}")
                raise

            # Write the result to the output JSONL immediately
            f.write(json.dumps(norm_row, ensure_ascii=False) + "\n")
            f.flush() # CRUCIAL: Write to disk immediately
            
            rows_written += 1
            if (rows_written % 10000 == 0) and (rows_written + skipped_count < total_rows):
                 logger.info(f"[normalize] {split_jsonl.name} progress: {rows_written + skipped_count} / {total_rows} total rows processed (Skipped: {skipped_count}, Written: {rows_written}).")

    logger.info(f"[normalize] Wrote normalized JSONL: {out_jsonl}. Total processed: {total_rows}. Skipped: {skipped_count}. Newly written: {rows_written}.")

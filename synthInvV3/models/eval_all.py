"""
Unified evaluation script — 8 models (V2 + V3, pitch + nopitch).

For every model:
  1. MAE  — evaluated on the model's own full test set (V2: avg over 5 splits)
  2. MSS  — evaluated on a FIXED 100-sample shared set that is identical
            for all 8 models, so scores are directly comparable.

The shared eval set is built from the intersection of V2-split_0 test and
V3-split_0 test (same preset_id + midi_note in both).  Ground-truth Vital
renders are cached and reused across all models (saves ~700 renders).

Outputs in synthInvV3/eval_results/:
  shared_eval_set.json   — 100 shared entries (reusable; rebuilt with --rebuild_shared)
  results.json           — full data: per-param MAE, per-sample MSS scores
  summary.csv            — one row per model (mae, mss_avg, mss_fftXXXX)
  per_param_mae.csv      — parameter x model MAE matrix

Usage:
    cd synthInvV3
    python -m models.eval_all                    # MAE + MSS (100 samples)
    python -m models.eval_all --mss_subset 0     # MAE only (fast)
    python -m models.eval_all --rebuild_shared   # Force-rebuild shared eval set
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ── Path setup ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent   # synthInvV3/
REPO_ROOT    = PROJECT_ROOT.parent                       # SynthInv/

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "data_pipeline"))

from models.models     import build_model, get_param_order
from models.train      import MultiScaleMelDataset, evaluate, get_collate_fn
from config.file_paths import SPLITS_DIR, CHECKPOINTS_DIR
from config.vital_config      import VITAL_VST3_PLUGIN_PATH, VITAL_PRESET_FILE_PATH, MIDI_INFO
from config.parameters_config import NORMALIZATION_CONFIG

# V3 raw spectrogram directory (has mels for all V2 presets too)
_V3_SPEC_DIR = (
    Path(__file__).resolve().parent.parent
    / "data_pipeline" / "data" / "spectrograms" / "multiscale"
)

# ── Models to evaluate ─────────────────────────────────────────────────────────
#   (model_name, version, display_label)
MODELS_TO_EVAL: List[Tuple[str, str, str]] = [
    ("convnext-tiny-v2",         "v2", "V2 ConvNeXt-tiny +pitch"),
    ("convnext-tiny-v2-nopitch", "v2", "V2 ConvNeXt-tiny"),
    ("ast-small-v2",             "v2", "V2 AST-small +pitch"),
    ("ast-small-v2-nopitch",     "v2", "V2 AST-small"),
    ("convnext-tiny-v2",         "v3", "V3 ConvNeXt-tiny +pitch"),
    ("convnext-tiny-v2-nopitch", "v3", "V3 ConvNeXt-tiny"),
    ("ast-small-v2",             "v3", "V3 AST-small +pitch"),
    ("ast-small-v2-nopitch",     "v3", "V3 AST-small"),
]

# ── Paths ──────────────────────────────────────────────────────────────────────
EVAL_DIR         = PROJECT_ROOT / "eval_results"
SHARED_SET_PATH  = EVAL_DIR / "shared_eval_set.json"

V2_SPLITS_DIR    = REPO_ROOT / "synthInvV2" / "data_pipeline" / "data" / "splits"
V3_SPLITS_DIR    = SPLITS_DIR
V2_CKPTS_DIR     = REPO_ROOT / "synthInvV2" / "checkpoints"
V3_CKPTS_DIR     = CHECKPOINTS_DIR

_DISCRETE_DIR    = REPO_ROOT / "synthInvV1" / "data_pipeline" / "data" / "parameters" / "discrete_values"
_EPS             = 1e-4


# ══════════════════════════════════════════════════════════════════════════════
# V2 mel extraction helpers
#
# V2 used librosa.feature.melspectrogram + librosa.power_to_db(S, ref=1.0).
# V3 used torchaudio.MelSpectrogram + 10*log10(S.clamp(1e-10)).
# The raw values differ substantially, so V2 models must receive mels
# extracted the V2 way.
#
# Since all original WAVs were deleted, we re-render them from ground-truth
# params via Vital and cache the results (WAV + raw mel) in eval_results/.
# V2 normalization stats are then applied per-split.
# ══════════════════════════════════════════════════════════════════════════════

# V2 mel extraction parameters (from synthInvV2/data_pipeline/config/parameters_config.py)
_V2_MULTISCALE = {
    "fine":   {"n_fft": 512,  "hop_length": 128},
    "mid":    {"n_fft": 2048, "hop_length": 512},
    "coarse": {"n_fft": 8192, "hop_length": 2048},
}
_V2_MEL_CFG = {"n_mels": 128, "fmin": 20.0, "fmax": 12000.0, "power": 2.0}

_V2_WAV_CACHE = EVAL_DIR / "v2_wav_cache"
_V2_MEL_CACHE = EVAL_DIR / "v2_mel_cache"


def _extract_v2_mels_from_wav(wav_path: Path) -> Dict[str, np.ndarray]:
    """Extract all 3 scales using V2's exact librosa method."""
    import librosa as _librosa
    y, _ = _librosa.load(str(wav_path), sr=44100, mono=True)
    out: Dict[str, np.ndarray] = {}
    for scale, cfg in _V2_MULTISCALE.items():
        S = _librosa.feature.melspectrogram(
            y=y, sr=44100,
            n_mels=_V2_MEL_CFG["n_mels"],
            n_fft=cfg["n_fft"],
            hop_length=cfg["hop_length"],
            fmin=_V2_MEL_CFG["fmin"],
            fmax=_V2_MEL_CFG["fmax"],
            power=_V2_MEL_CFG["power"],
        )
        out[scale] = _librosa.power_to_db(S, ref=1.0).astype(np.float32)  # (128, T)
    return out


def prepare_v2_mels(
    shared: List[Dict[str, Any]],
    v2_stats: Dict[str, Any],
) -> Dict[Tuple[str, int], Dict[str, np.ndarray]]:
    """
    For each shared sample:
      1. Render WAV from raw_params via Vital  (cached on disk)
      2. Extract V2 librosa mels               (cached on disk)
      3. Apply V2 split_0 normalization stats
    Returns dict keyed by (preset_id, midi_note) → {scale: normed_mel_array}.
    """
    _V2_WAV_CACHE.mkdir(parents=True, exist_ok=True)
    _V2_MEL_CACHE.mkdir(parents=True, exist_ok=True)

    result: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    n_rendered = 0

    for row in shared:
        pid  = row["preset_id"]
        midi = int(row["midi_note"])
        key  = (pid, midi)

        # Check if all 3 cached mels exist
        mel_paths = {s: _V2_MEL_CACHE / f"{pid}_note{midi}_{s}.npy" for s in _V2_MULTISCALE}
        if all(p.exists() for p in mel_paths.values()):
            raw_mels = {s: np.load(mel_paths[s]) for s in _V2_MULTISCALE}
        else:
            # Render WAV
            wav_path = _V2_WAV_CACHE / f"{pid}_note{midi}.wav"
            if not wav_path.exists():
                audio = _vital_render(row["raw_params"], midi, raw=True)
                if audio is None:
                    print(f"    [V2 render failed] {pid} note{midi}")
                    continue
                import soundfile as sf
                sf.write(str(wav_path), audio, 44100)
                n_rendered += 1

            raw_mels = _extract_v2_mels_from_wav(wav_path)
            for s, arr in raw_mels.items():
                np.save(mel_paths[s], arr)

        # Apply V2 split_0 normalization
        normed: Dict[str, np.ndarray] = {}
        for scale, raw in raw_mels.items():
            mean, std, eps = v2_stats[scale]
            normed[scale] = (raw - mean[:, np.newaxis]) / (std[:, np.newaxis] + eps)
        result[key] = normed

    if n_rendered:
        print(f"    Rendered {n_rendered} new WAVs for V2 mel cache.")
    print(f"    V2 mel cache ready: {len(result)}/{len(shared)} samples.")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Param helpers
# ══════════════════════════════════════════════════════════════════════════════

def _parse_discrete_value(s: str) -> float:
    return float(s.replace(" secs","").replace(" semitones","").replace("v","").strip())


def _load_discrete_values() -> Dict[str, List[float]]:
    result: Dict[str, List[float]] = {}
    if not _DISCRETE_DIR.exists():
        return result
    for jf in _DISCRETE_DIR.glob("*_values.json"):
        name = jf.stem.replace("_values", "")
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            raw  = data["values"] if isinstance(data, dict) else data
            result[name] = sorted(_parse_discrete_value(v) for v in raw)
        except Exception:
            pass
    return result


DISCRETE_VALUES: Dict[str, List[float]] = _load_discrete_values()


def _snap(value: float, sorted_vals: List[float]) -> float:
    idx = bisect.bisect_left(sorted_vals, value)
    if idx == 0:              return sorted_vals[0]
    if idx == len(sorted_vals): return sorted_vals[-1]
    lo, hi = sorted_vals[idx - 1], sorted_vals[idx]
    return lo if abs(value - lo) <= abs(value - hi) else hi


def denormalize_param(name: str, v: float) -> float:
    cfg  = NORMALIZATION_CONFIG["parameters"][name]
    xmin, xmax = float(cfg["min"]), float(cfg["max"])
    if cfg.get("scale") == "log10":
        zmin = math.log10(max(xmin, _EPS))
        zmax = math.log10(max(xmax, _EPS))
        val  = float(10 ** (v * (zmax - zmin) + zmin))
    else:
        val = float(v * (xmax - xmin) + xmin)
    return _snap(val, DISCRETE_VALUES[name]) if name in DISCRETE_VALUES else val


def denormalize_params(pred_norm: List[float], param_order: List[str]) -> Dict[str, float]:
    return {n: denormalize_param(n, val) for n, val in zip(param_order, pred_norm)}


def format_for_vital(name: str, value: float):
    if name in ("envelope_1_attack", "envelope_1_decay",
                "envelope_2_attack", "envelope_2_decay"):
        return f"{value} secs"
    if name == "filter_1_cutoff":
        return f"{value} semitones"
    if name == "oscillator_1_unison_voices":
        return f"{int(round(value))}v"
    return value


# ══════════════════════════════════════════════════════════════════════════════
# Vital rendering
# ══════════════════════════════════════════════════════════════════════════════

def _vital_render(params: Dict[str, Any], midi_note: int, raw: bool) -> Optional[np.ndarray]:
    """
    raw=True  → params values are already Vital strings (ground truth).
    raw=False → params values are floats; format_for_vital is applied first.
    """
    try:
        from pedalboard import load_plugin
        from mido import Message

        sr       = MIDI_INFO["SAMPLE_RATE"]
        duration = MIDI_INFO["DURATION_SECONDS"]
        velocity = MIDI_INFO["VELOCITY"]
        buf_size = MIDI_INFO["BUFFER_SIZE"]

        plugin = load_plugin(str(VITAL_VST3_PLUGIN_PATH))
        plugin.load_preset(str(VITAL_PRESET_FILE_PATH))

        for k, v in params.items():
            try:
                setattr(plugin, k, v if raw else format_for_vital(k, v))
            except Exception:
                pass

        msgs = [
            Message("note_on",  note=midi_note, velocity=velocity, time=0),
            Message("note_off", note=midi_note, velocity=0,        time=duration),
        ]
        audio = plugin(
            midi_messages=msgs, duration=duration,
            sample_rate=sr, num_channels=2, buffer_size=buf_size,
        )
        del plugin
        return audio.mean(axis=0).astype(np.float32)
    except Exception as e:
        print(f"    [Vital render error] {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# MSS loss
# ══════════════════════════════════════════════════════════════════════════════

_FFT_SIZES = (8192, 2048, 512, 128)


def mss_loss(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    import librosa
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    total, out = 0.0, {}
    for fft in _FFT_SIZES:
        hop = fft // 4
        Sa  = np.abs(librosa.stft(a, n_fft=fft, hop_length=hop))
        Sb  = np.abs(librosa.stft(b, n_fft=fft, hop_length=hop))
        sc  = np.linalg.norm(Sa - Sb, "fro") / (np.linalg.norm(Sa, "fro") + 1e-8)
        lm  = float(np.mean(np.abs(np.log(Sa + 1e-7) - np.log(Sb + 1e-7))))
        val = float(sc) + lm
        out[f"mss_fft{fft}"] = val
        total += val
    out["mss_avg"] = total / len(_FFT_SIZES)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Path helpers
# ══════════════════════════════════════════════════════════════════════════════

def _splits_dir(version: str) -> Path:
    return V2_SPLITS_DIR if version == "v2" else V3_SPLITS_DIR


def _ckpts_dir(version: str) -> Path:
    return V2_CKPTS_DIR if version == "v2" else V3_CKPTS_DIR


def _ckpt_path(model_name: str, version: str, split_idx: int) -> Path:
    d = _ckpts_dir(version) / model_name
    if version == "v2":
        return d / f"best_{model_name}_split_{split_idx}.pt"
    return d / f"best_{model_name}.pt"


def _resolve(stored: str, fallback_root: Path) -> Path:
    p = Path(stored)
    if p.exists():
        return p
    # Try rebasing under fallback_root using the data_pipeline anchor
    parts  = p.parts
    anchor = "data_pipeline"
    if anchor in parts:
        idx = parts.index(anchor)
        p2  = fallback_root.parent / Path(*parts[idx:])
        if p2.exists():
            return p2
    raise FileNotFoundError(f"Cannot resolve path: {stored}")


# ══════════════════════════════════════════════════════════════════════════════
# Shared eval set
# ══════════════════════════════════════════════════════════════════════════════

def build_shared_eval_set(n: int = 100, seed: int = 42) -> List[Dict[str, Any]]:
    """
    Finds (preset_id, midi_note) pairs present in BOTH V2-split_0 test AND
    V3-split_0 test.  Stores V2 mel paths alongside V3 mel paths so every
    model can use its own normalization.
    """
    print("Building shared eval set...")

    v2_rows: Dict[Tuple[str, int], Dict] = {}
    with open(V2_SPLITS_DIR / "split_0" / "test_norm.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            v2_rows[(r["preset_id"], int(r["midi_note"]))] = r

    v3_rows: Dict[Tuple[str, int], Dict] = {}
    with open(V3_SPLITS_DIR / "split_0" / "test_norm.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            v3_rows[(r["preset_id"], int(r["midi_note"]))] = r

    common = sorted(set(v2_rows.keys()) & set(v3_rows.keys()))
    print(f"  V2 test: {len(v2_rows)}  V3 test: {len(v3_rows)}  Intersection: {len(common)}")

    rng     = random.Random(seed)
    sampled = rng.sample(common, min(n, len(common)))

    shared: List[Dict[str, Any]] = []
    for pid, midi in sampled:
        v2r, v3r = v2_rows[(pid, midi)], v3_rows[(pid, midi)]
        shared.append({
            "preset_id":          pid,
            "midi_note":          midi,
            "pitch_norm":         float(v3r["pitch_norm"]),
            "normalized_params":  v3r["normalized_params"],
            "raw_params":         v3r["raw_params"],
            # V2 mel paths (normalized with V2 stats)
            "v2_fine_norm_path":   v2r["spec_fine_norm_path"],
            "v2_mid_norm_path":    v2r["spec_mid_norm_path"],
            "v2_coarse_norm_path": v2r["spec_coarse_norm_path"],
            # V3 mel paths (normalized with V3 stats)
            "v3_fine_norm_path":   v3r["spec_fine_norm_path"],
            "v3_mid_norm_path":    v3r["spec_mid_norm_path"],
            "v3_coarse_norm_path": v3r["spec_coarse_norm_path"],
        })

    return shared


# ══════════════════════════════════════════════════════════════════════════════
# MAE evaluation
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def eval_mae_v2_on_shared(
    model_name:  str,
    shared:      List[Dict[str, Any]],
    v2_mel_cache: Dict[Tuple[str, int], Dict[str, np.ndarray]],
    device:      torch.device,
) -> Dict[str, Any]:
    """
    MAE for V2 models evaluated on the shared 100-sample set.
    Uses rendered+extracted V2-format mels from v2_mel_cache.
    Uses split_0 checkpoint (shared samples are from V2 split_0 test set).
    """
    param_order   = get_param_order()
    is_pretrained = "convnext" in model_name or "ast" in model_name

    ckpt_p = _ckpt_path(model_name, "v2", split_idx=0)
    if not ckpt_p.exists():
        print(f"    [skip: {ckpt_p.name} not found]")
        return {"mean_mae": float("nan"), "std_mae": 0.0, "per_param_mae": {}, "n_splits": 0}

    ckpt  = torch.load(ckpt_p, map_location=device, weights_only=True)
    model = build_model(model_name, multiscale=True)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    mae_sum  = 0.0
    per_sum  = np.zeros(len(param_order))
    n_valid  = 0

    for row in shared:
        pid  = row["preset_id"]
        midi = int(row["midi_note"])
        key  = (pid, midi)

        mels = v2_mel_cache.get(key)
        if mels is None:
            continue

        fine, mid, coarse = mels["fine"], mels["mid"], mels["coarse"]

        if is_pretrained:
            T = 224
            def _pc(arr: np.ndarray) -> torch.Tensor:
                t = torch.from_numpy(arr).unsqueeze(0)
                t = F.pad(t, (0, max(0, T - t.shape[-1])), value=t.min().item())
                return t[..., :T]
            mel_input = torch.cat([_pc(fine), _pc(mid), _pc(coarse)], dim=0).unsqueeze(0).to(device)
        else:
            def _pad_crop(arr: np.ndarray, tgt: int) -> torch.Tensor:
                t = torch.from_numpy(arr).unsqueeze(0)
                if t.shape[-1] < tgt:
                    t = F.pad(t, (0, tgt - t.shape[-1]))
                return t[..., :tgt]
            mel_input = (
                _pad_crop(fine, 448).unsqueeze(0).to(device),
                _pad_crop(mid,  224).unsqueeze(0).to(device),
                _pad_crop(coarse, 86).unsqueeze(0).to(device),
            )

        pitch_t   = torch.tensor([[float(row["pitch_norm"])]], dtype=torch.float32).to(device)
        pred_norm = model(mel_input, pitch_t).squeeze(0).cpu().numpy()

        gt_norm = np.array([float(row["normalized_params"][n]) for n in param_order])
        diff    = np.abs(pred_norm - gt_norm)
        mae_sum += diff.mean()
        per_sum += diff
        n_valid += 1

    del model
    torch.cuda.empty_cache()

    if n_valid == 0:
        return {"mean_mae": float("nan"), "std_mae": 0.0, "per_param_mae": {}, "n_splits": 0}

    mean_mae = float(mae_sum / n_valid)
    per_param = {n: float(per_sum[i] / n_valid) for i, n in enumerate(param_order)}
    print(f"    split 0 (shared {n_valid} samples): MAE={mean_mae:.4f}")
    return {
        "mean_mae":      mean_mae,
        "std_mae":       0.0,
        "split_maes":    [mean_mae],
        "per_param_mae": per_param,
        "n_splits":      1,
        "n_test":        n_valid,
        "note":          "V2 evaluated on shared 100-sample set (WAVs re-rendered from GT params)",
    }


def eval_mae(
    model_name:   str,
    version:      str,
    device:       torch.device,
    batch_size:   int = 256,
    num_workers:  int = 4,
    shared:       Optional[List[Dict[str, Any]]] = None,
    v2_mel_cache: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    V2: MAE on shared 100 samples using re-rendered V2-format mels.
    V3: MAE on full test set (16,763 samples).
    """
    if version == "v2":
        return eval_mae_v2_on_shared(model_name, shared, v2_mel_cache, device)

    # V3 path — full test set
    param_order = get_param_order()
    collate_fn  = get_collate_fn(model_name, multiscale=True)
    splits_dir  = _splits_dir(version)

    ckpt_p  = _ckpt_path(model_name, version, 0)
    jsonl_p = splits_dir / "split_0" / "test_norm.jsonl"

    if not ckpt_p.exists():
        print(f"    [skip: {ckpt_p.name} not found]")
        return {"mean_mae": float("nan"), "std_mae": 0.0, "per_param_mae": {}, "n_splits": 0}

    try:
        ds     = MultiScaleMelDataset(jsonl_p, param_order, multiscale=True)
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
            collate_fn=collate_fn,
            persistent_workers=(num_workers > 0),
        )
        ckpt  = torch.load(ckpt_p, map_location=device, weights_only=True)
        model = build_model(model_name, multiscale=True)
        model.load_state_dict(ckpt["model_state"])
        model.to(device)

        metrics = evaluate(model, loader, device, param_order, model_name, multiscale=True)
        print(f"    split 0: MAE={metrics['mae']:.4f}")
        del model
        torch.cuda.empty_cache()

        return {
            "mean_mae":      float(metrics["mae"]),
            "std_mae":       0.0,
            "split_maes":    [float(metrics["mae"])],
            "per_param_mae": {n: float(metrics[f"mae/{n}"]) for n in param_order},
            "n_splits":      1,
            "n_test":        len(ds),
        }
    except Exception as e:
        print(f"    [error] {e}")
        import traceback; traceback.print_exc()
        return {"mean_mae": float("nan"), "std_mae": 0.0, "per_param_mae": {}, "n_splits": 0}


# ══════════════════════════════════════════════════════════════════════════════
# MSS evaluation on shared set
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def eval_mss_shared(
    model_name:   str,
    version:      str,
    shared:       List[Dict[str, Any]],
    gt_cache:     Dict[Tuple[str, int], Optional[np.ndarray]],
    device:       torch.device,
    v2_mel_cache: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Runs MSS on the shared eval set using split_0 checkpoint.
    GT renders are looked up in gt_cache (keyed by (preset_id, midi_note))
    and added on first miss.
    """
    param_order   = get_param_order()
    is_pretrained = "convnext" in model_name or "ast" in model_name

    # mel_cache is only used for V2; passed in from main()
    mel_prefix = version  # "v2" or "v3"

    ckpt_p = _ckpt_path(model_name, version, split_idx=0)
    if not ckpt_p.exists():
        print(f"    [MSS skip: {ckpt_p.name} not found]")
        return {}

    ckpt  = torch.load(ckpt_p, map_location=device, weights_only=True)
    model = build_model(model_name, multiscale=True)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    per_sample: List[Dict[str, Any]] = []
    n_skipped = 0

    for i, row in enumerate(shared):
        pid       = row["preset_id"]
        midi_note = int(row["midi_note"])
        gt_key    = (pid, midi_note)

        try:
            # ── Ground-truth render (cached) ─────────────────────────────────
            if gt_key not in gt_cache:
                gt_cache[gt_key] = _vital_render(row["raw_params"], midi_note, raw=True)
            ref_audio = gt_cache[gt_key]
            if ref_audio is None:
                n_skipped += 1
                continue

            # ── Load mel (version-specific) ──────────────────────────────────
            if version == "v2":
                mels = v2_mel_cache.get(gt_key)
                if mels is None:
                    n_skipped += 1
                    continue
                fine, mid, coarse = mels["fine"], mels["mid"], mels["coarse"]
            else:
                fine   = np.load(_resolve(row["v3_fine_norm_path"],   PROJECT_ROOT / "data_pipeline")).astype(np.float32)
                mid    = np.load(_resolve(row["v3_mid_norm_path"],    PROJECT_ROOT / "data_pipeline")).astype(np.float32)
                coarse = np.load(_resolve(row["v3_coarse_norm_path"], PROJECT_ROOT / "data_pipeline")).astype(np.float32)

            # ── Build mel input tensor ───────────────────────────────────────
            if is_pretrained:
                T = 224
                def _pc(arr: np.ndarray) -> torch.Tensor:
                    t = torch.from_numpy(arr).unsqueeze(0)
                    t = F.pad(t, (0, max(0, T - t.shape[-1])), value=t.min().item())
                    return t[..., :T]
                mel_input = torch.cat([_pc(fine), _pc(mid), _pc(coarse)], dim=0).unsqueeze(0).to(device)
            else:
                # Baseline CNN — fixed crop/pad widths matching collate_baseline_multiscale
                def _pad_crop(arr: np.ndarray, tgt: int) -> torch.Tensor:
                    t = torch.from_numpy(arr).unsqueeze(0)
                    if t.shape[-1] < tgt:
                        t = F.pad(t, (0, tgt - t.shape[-1]))
                    return t[..., :tgt]
                mel_input = (
                    _pad_crop(fine,    448).unsqueeze(0).to(device),
                    _pad_crop(mid,     224).unsqueeze(0).to(device),
                    _pad_crop(coarse,   86).unsqueeze(0).to(device),
                )

            pitch_t   = torch.tensor([[float(row["pitch_norm"])]], dtype=torch.float32).to(device)
            pred_norm = model(mel_input, pitch_t).squeeze(0).cpu().tolist()
            pred_params = denormalize_params(pred_norm, param_order)

            # ── Predicted render ─────────────────────────────────────────────
            pred_audio = _vital_render(pred_params, midi_note, raw=False)
            if pred_audio is None:
                n_skipped += 1
                continue

            mss = mss_loss(ref_audio, pred_audio)
            per_sample.append({
                "preset_id":  pid,
                "midi_note":  midi_note,
                **mss,
            })

            done = len(per_sample)
            if done % 10 == 0:
                avg = np.mean([r["mss_avg"] for r in per_sample])
                print(f"    {done}/{len(shared)} done  mss_avg={avg:.4f}")

        except Exception as e:
            print(f"    [sample {i} ({pid}) error] {e}")
            n_skipped += 1

    del model
    torch.cuda.empty_cache()

    if not per_sample:
        return {"mss_avg": float("nan"), "n_samples": 0, "per_sample": []}

    agg: Dict[str, Any] = {
        k: float(np.mean([r[k] for r in per_sample]))
        for k in ["mss_avg"] + [f"mss_fft{f}" for f in _FFT_SIZES]
    }
    agg["n_samples"]  = len(per_sample)
    agg["n_skipped"]  = n_skipped
    agg["per_sample"] = per_sample
    return agg


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main(args: argparse.Namespace) -> None:
    EVAL_DIR.mkdir(exist_ok=True)

    # Filter to requested models only (--only flag)
    models_to_run = MODELS_TO_EVAL
    if args.only:
        only_keys = {k.strip() for k in args.only.split(",")}
        models_to_run = [
            (mn, v, d) for mn, v, d in MODELS_TO_EVAL
            if f"{v}/{mn}" in only_keys
        ]
        if not models_to_run:
            print(f"ERROR: --only keys {only_keys} matched no models.")
            return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Models : {len(models_to_run)}")

    # ── Shared eval set ────────────────────────────────────────────────────────
    if SHARED_SET_PATH.exists() and not args.rebuild_shared:
        shared: List[Dict[str, Any]] = json.loads(SHARED_SET_PATH.read_text(encoding="utf-8"))
        print(f"Loaded shared eval set: {SHARED_SET_PATH}  ({len(shared)} samples)")
    else:
        shared = build_shared_eval_set(n=args.n_shared, seed=42)
        SHARED_SET_PATH.write_text(json.dumps(shared, indent=2), encoding="utf-8")
        print(f"Shared eval set saved: {SHARED_SET_PATH}  ({len(shared)} samples)")

    mss_samples = shared[:args.mss_subset] if args.mss_subset > 0 else []

    # ── V2 mel cache (rendered WAVs + librosa extraction + V2 stats) ───────────
    # Built once, shared across all 4 V2 models for both MAE and MSS
    v2_stats: Dict[str, Any] = {}
    for scale in ("fine", "mid", "coarse"):
        s = np.load(V2_SPLITS_DIR / "split_0" / f"mel_stats_{scale}.npz")
        v2_stats[scale] = (
            s["mel_mean"].astype(np.float32),
            s["mel_std"].astype(np.float32),
            float(s["eps"].item() if hasattr(s["eps"], "item") else s["eps"]),
        )

    any_v2 = any(v == "v2" for _, v, _ in models_to_run)
    v2_mel_cache: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    if any_v2:
        print("\nPreparing V2 mel cache (render + librosa extraction)...")
        v2_mel_cache = prepare_v2_mels(shared, v2_stats)

    # GT renders are expensive — cache them across models
    gt_cache: Dict[Tuple[str, int], Optional[np.ndarray]] = {}

    # Load existing results so we can merge (preserves other models when --only is used)
    results_path = EVAL_DIR / "results.json"
    all_results: Dict[str, Any] = {}
    if args.only and results_path.exists():
        all_results = json.loads(results_path.read_text(encoding="utf-8"))

    for model_name, version, display in models_to_run:
        key = f"{version}/{model_name}"
        print(f"\n{'='*62}")
        print(f"  {display}  [{key}]")
        print(f"{'='*62}")

        entry: Dict[str, Any] = {
            "model_name":   model_name,
            "version":      version,
            "display_name": display,
        }

        # ── MAE ───────────────────────────────────────────────────────────────
        if not args.skip_mae:
            print("  [MAE]")
            mae = eval_mae(model_name, version, device,
                           args.batch_size, args.num_workers,
                           shared=shared, v2_mel_cache=v2_mel_cache)
            entry.update(mae)
            mean, std = mae["mean_mae"], mae["std_mae"]
            n_note = f"  (n={mae.get('n_test','?')})" if version == "v2" else f"  (n={mae.get('n_test','?')})"
            print(f"  MAE: {mean:.4f}{n_note}")

        # ── MSS ───────────────────────────────────────────────────────────────
        if mss_samples:
            print(f"  [MSS on {len(mss_samples)} shared samples]")
            mss = eval_mss_shared(model_name, version, mss_samples,
                                  gt_cache, device, v2_mel_cache=v2_mel_cache)
            entry["mss"] = mss
            if "mss_avg" in mss and not math.isnan(mss["mss_avg"]):
                print(f"  MSS avg: {mss['mss_avg']:.4f}  (N={mss['n_samples']})")
            else:
                print("  MSS: failed or skipped")

        all_results[key] = entry

    # ── Serialize (numpy → Python) ─────────────────────────────────────────────
    def _j(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):  return obj.tolist()
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, dict):        return {k: _j(v) for k, v in obj.items()}
        if isinstance(obj, list):        return [_j(v) for v in obj]
        return obj

    # ── results.json ──────────────────────────────────────────────────────────
    results_path.write_text(json.dumps(_j(all_results), indent=2), encoding="utf-8")
    print(f"\nResults  : {results_path}")

    # Canonical model order for all output files
    ordered_keys = [f"{v}/{mn}" for mn, v, _ in MODELS_TO_EVAL]

    # ── summary.csv ───────────────────────────────────────────────────────────
    summary_path = EVAL_DIR / "summary.csv"
    fields = [
        "key", "display_name", "version", "model_name",
        "mean_mae", "std_mae", "n_splits",
        "mss_avg", "mss_fft8192", "mss_fft2048", "mss_fft512", "mss_fft128",
        "mss_n_samples",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key in ordered_keys:
            if key not in all_results:
                continue
            r = all_results[key]
            mss = r.get("mss", {})
            def _fmt(x, fallback=""):
                return f"{x:.5f}" if isinstance(x, float) and not math.isnan(x) else fallback
            w.writerow({
                "key":          key,
                "display_name": r.get("display_name", ""),
                "version":      r.get("version", ""),
                "model_name":   r.get("model_name", ""),
                "mean_mae":     _fmt(r.get("mean_mae", float("nan"))),
                "std_mae":      _fmt(r.get("std_mae",  0.0)),
                "n_splits":     r.get("n_splits", ""),
                "mss_avg":      _fmt(mss.get("mss_avg",     float("nan"))),
                "mss_fft8192":  _fmt(mss.get("mss_fft8192", float("nan"))),
                "mss_fft2048":  _fmt(mss.get("mss_fft2048", float("nan"))),
                "mss_fft512":   _fmt(mss.get("mss_fft512",  float("nan"))),
                "mss_fft128":   _fmt(mss.get("mss_fft128",  float("nan"))),
                "mss_n_samples": mss.get("n_samples", ""),
            })
    print(f"Summary  : {summary_path}")

    # ── per_param_mae.csv ─────────────────────────────────────────────────────
    param_order  = get_param_order()
    pp_path      = EVAL_DIR / "per_param_mae.csv"
    result_list  = [all_results[k] for k in ordered_keys if k in all_results]
    with open(pp_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["parameter"] + [r["display_name"] for r in result_list])
        for param in param_order:
            row = [param]
            for r in result_list:
                v = r.get("per_param_mae", {}).get(param, "")
                row.append(f"{v:.5f}" if isinstance(v, float) else v)
            w.writerow(row)
    print(f"Per-param: {pp_path}")

    # ── Print comparison table ─────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print(f"  SUMMARY")
    print(f"{'='*62}")
    print(f"  {'Model':<30} {'MAE':>8}  {'MSS avg':>9}")
    print(f"  {'-'*30}  {'-'*8}  {'-'*9}")
    for key in ordered_keys:
        if key not in all_results:
            continue
        r = all_results[key]
        mae_str = f"{r['mean_mae']:.4f}" if not math.isnan(r.get('mean_mae', float('nan'))) else "  N/A "
        mss_val = r.get("mss", {}).get("mss_avg", float("nan"))
        mss_str = f"{mss_val:.4f}" if not math.isnan(mss_val) else "  N/A "
        print(f"  {r['display_name']:<30} {mae_str:>8}  {mss_str:>9}")
    print(f"{'='*62}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified V2+V3 evaluation (MAE + MSS)")
    p.add_argument("--n_shared",       type=int,  default=100,
                   help="Size of the shared MSS eval set (default: 100)")
    p.add_argument("--mss_subset",     type=int,  default=100,
                   help="Number of shared samples to use for MSS (0 = skip MSS)")
    p.add_argument("--batch_size",     type=int,  default=256)
    p.add_argument("--num_workers",    type=int,  default=4)
    p.add_argument("--skip_mae",       action="store_true",
                   help="Skip MAE evaluation (only run MSS)")
    p.add_argument("--rebuild_shared", action="store_true",
                   help="Force-rebuild the shared eval set even if it already exists")
    p.add_argument("--only",           type=str,  default="",
                   help="Comma-separated list of model keys to evaluate, e.g. "
                        "v3/ast-small-v2,v3/ast-small-v2-nopitch  "
                        "(default: all models)")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
